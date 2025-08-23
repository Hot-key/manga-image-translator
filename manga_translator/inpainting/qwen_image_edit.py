import asyncio
import io
import logging
from typing import Optional, Tuple
import warnings

import cv2
import numpy as np
import torch
from PIL import Image

from .common import OfflineInpainter
from ..config import InpainterConfig

logger = logging.getLogger(__name__)

try:
    from diffusers import QwenImageEditPipeline
    import torch
    QWEN_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Qwen dependencies not available: {e}")
    QWEN_AVAILABLE = False


class QwenImageEditInpainter(OfflineInpainter):
    _MODEL_MAPPING = {
        'qwen': {
            'url': 'https://huggingface.co/Qwen/Qwen-Image-Edit/resolve/main/README.md',
            'file': 'README.md',
            'model_id': 'Qwen/Qwen-Image-Edit',
            'revision': 'main'
        }
    }

    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        self.pipeline = None

    async def download(self):
        """Download model files if needed"""
        if not QWEN_AVAILABLE:
            raise ImportError("Qwen dependencies not installed. Please install: transformers torch pillow")
        
        # Download placeholder file to satisfy framework requirement
        await super().download()
        logger.info("Qwen-Image-Edit model will be downloaded on first use")

    async def _load(self, device: str, **kwargs):
        """Load the Qwen-Image-Edit pipeline"""
        if not QWEN_AVAILABLE:
            raise ImportError("Qwen dependencies not installed. Please install: pip install git+https://github.com/huggingface/diffusers")
            
        if self.pipeline is not None and self.device == device:
            return
            
        self.device = device
        model_info = self._MODEL_MAPPING['qwen']
        
        try:
            logger.info(f"Loading Qwen-Image-Edit pipeline on {device}...")
            
            # Load pipeline
            self.pipeline = QwenImageEditPipeline.from_pretrained(
                model_info['model_id'],
                revision=model_info['revision'],
                torch_dtype=torch.bfloat16 if device == 'cuda' else torch.float32
            )
            
            # Move to device
            if device == 'cuda' and torch.cuda.is_available():
                self.pipeline = self.pipeline.to('cuda')
                self.pipeline.to(torch.bfloat16)
            elif device == 'mps' and torch.backends.mps.is_available():
                self.pipeline = self.pipeline.to('mps')
            else:
                self.pipeline = self.pipeline.to('cpu')
            
            self.pipeline.set_progress_bar_config(disable=True)
            
            logger.info("Qwen-Image-Edit pipeline loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Qwen-Image-Edit pipeline: {e}")
            raise

    def _crop_region(self, image: np.ndarray, mask: np.ndarray, padding: int = 50) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        """Crop the region of interest from image and mask"""
        # Find bounding box of mask
        mask_indices = np.where(mask > 0)
        if len(mask_indices[0]) == 0:
            # Empty mask, return original
            return image, mask, (0, 0, image.shape[1], image.shape[0])
            
        y_min, y_max = mask_indices[0].min(), mask_indices[0].max()
        x_min, x_max = mask_indices[1].min(), mask_indices[1].max()
        
        # Add padding
        h, w = image.shape[:2]
        y_min = max(0, y_min - padding)
        y_max = min(h, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(w, x_max + padding)
        
        # Crop regions
        cropped_image = image[y_min:y_max, x_min:x_max]
        cropped_mask = mask[y_min:y_max, x_min:x_max]
        
        return cropped_image, cropped_mask, (x_min, y_min, x_max, y_max)

    def _resize_if_needed(self, image: np.ndarray, max_size: int) -> Tuple[np.ndarray, float]:
        """Resize image if it's too large, return scale factor"""
        h, w = image.shape[:2]
        max_dim = max(h, w)
        
        if max_dim <= max_size:
            return image, 1.0
            
        scale = max_size / max_dim
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        return resized, scale

    def _prepare_mask_for_qwen(self, mask: np.ndarray) -> Image.Image:
        """Convert mask to PIL Image format expected by Qwen"""
        # Ensure mask is binary
        mask_binary = (mask > 127).astype(np.uint8) * 255
        
        # Convert to 3-channel if needed
        if len(mask_binary.shape) == 2:
            mask_binary = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2RGB)
            
        return Image.fromarray(mask_binary)

    async def _infer(self, image: np.ndarray, mask: np.ndarray, config: Optional[InpainterConfig], inpainting_size: int = 1024, verbose: bool = False) -> np.ndarray:
        """Perform inpainting using Qwen-Image-Edit"""
        config = config or InpainterConfig()
        
        # Get Qwen-specific config
        max_size = getattr(config, 'qwen_max_size', 512)
        padding = getattr(config, 'qwen_crop_padding', 50)
        prompt = getattr(config, 'qwen_prompt', "remove text and fill with appropriate background")
        quantization = getattr(config, 'qwen_quantization', '4bit')
        
        original_shape = image.shape
        
        try:
            # Crop to region of interest to save memory
            cropped_image, cropped_mask, crop_coords = self._crop_region(image, mask, padding)
            x_min, y_min, x_max, y_max = crop_coords
            
            # Resize if too large
            resized_image, scale = self._resize_if_needed(cropped_image, max_size)
            if scale != 1.0:
                new_h, new_w = resized_image.shape[:2]
                resized_mask = cv2.resize(cropped_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            else:
                resized_mask = cropped_mask
            
            # Convert to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB))
            
            if verbose:
                logger.info(f"Processing region: {resized_image.shape}, scale: {scale:.3f}")
                logger.info(f"Using prompt: {prompt}")
            
            # Prepare pipeline inputs
            generator = torch.manual_seed(0)  # For reproducible results
            inputs = {
                "image": pil_image,
                "prompt": prompt,
                "generator": generator,
                "true_cfg_scale": 4.0,
                "negative_prompt": "blurry, low quality, distorted",
                "num_inference_steps": 20 if quantization == '4bit' else 30,  # Fewer steps for faster processing
            }
            
            # Run inference
            with torch.inference_mode():
                output = self.pipeline(**inputs)
                result_pil = output.images[0]
            
            # Convert back to numpy array
            result_array = np.array(result_pil)
            result_image = cv2.cvtColor(result_array, cv2.COLOR_RGB2BGR)
            
            # Scale back up if needed
            if scale != 1.0:
                orig_h, orig_w = cropped_image.shape[:2]
                result_image = cv2.resize(result_image, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            
            # Place result back in original image
            result_full = image.copy()
            result_full[y_min:y_max, x_min:x_max] = result_image
            
            if verbose:
                logger.info("Qwen-Image-Edit processing completed successfully")
            
            return result_full
            
        except Exception as e:
            logger.error(f"Qwen inpainting failed: {e}")
            logger.warning("Falling back to enhanced OpenCV inpainting")
            
            # Fallback to enhanced OpenCV inpainting
            try:
                cropped_image, cropped_mask, crop_coords = self._crop_region(image, mask, padding)
                x_min, y_min, x_max, y_max = crop_coords
                
                resized_image, scale = self._resize_if_needed(cropped_image, max_size)
                if scale != 1.0:
                    new_h, new_w = resized_image.shape[:2]
                    resized_mask = cv2.resize(cropped_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                else:
                    resized_mask = cropped_mask
                
                # Enhanced inpainting
                result1 = cv2.inpaint(resized_image, resized_mask, 3, cv2.INPAINT_TELEA)
                result2 = cv2.inpaint(resized_image, resized_mask, 3, cv2.INPAINT_NS)
                result_image = cv2.addWeighted(result1, 0.6, result2, 0.4, 0)
                
                if scale != 1.0:
                    orig_h, orig_w = cropped_image.shape[:2]
                    result_image = cv2.resize(result_image, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
                
                result_full = image.copy()
                result_full[y_min:y_max, x_min:x_max] = result_image
                return result_full
                
            except Exception as fallback_e:
                logger.error(f"Fallback inpainting also failed: {fallback_e}")
                return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)

    async def _unload(self):
        """Unload the Qwen-Image-Edit pipeline"""
        if hasattr(self, 'pipeline') and self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        logger.info("Qwen-Image-Edit pipeline unloaded")