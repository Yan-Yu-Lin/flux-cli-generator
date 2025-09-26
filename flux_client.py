import os
import requests
import time
import base64
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass
from datetime import datetime
from PIL import Image
from io import BytesIO
from pathlib import Path


@dataclass
class GenerationRequest:
    id: str
    prompt: str
    polling_url: str
    status: str = "pending"
    result_url: Optional[str] = None
    created_at: datetime = None
    completed_at: Optional[datetime] = None
    input_image_path: Optional[str] = None  # For tracking edit source
    request_type: str = "generation"  # "generation" or "edit"

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()


class FluxClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("BFL_API_KEY")
        if not self.api_key:
            raise ValueError("BFL_API_KEY not found in environment or provided")
        
        self.base_url = "https://api.bfl.ai/v1"
        self.headers = {
            'accept': 'application/json',
            'x-key': self.api_key,
            'Content-Type': 'application/json',
        }

    def generate_image(self, prompt: str, aspect_ratio: str = "1:1", model: str = "flux-kontext-max") -> GenerationRequest:
        """Submit a generation request to the BFL API"""
        response = requests.post(
            f'{self.base_url}/{model}',
            headers=self.headers,
            json={
                'prompt': prompt,
                'aspect_ratio': aspect_ratio
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"API request failed: {response.status_code} - {response.text}")
        
        data = response.json()
        return GenerationRequest(
            id=data["id"],
            prompt=prompt,
            polling_url=data["polling_url"]
        )

    def poll_result(self, request: GenerationRequest) -> Tuple[bool, Optional[str]]:
        """Poll for generation result. Returns (is_complete, result_url)"""
        response = requests.get(request.polling_url, headers=self.headers)
        
        if response.status_code != 200:
            raise Exception(f"Polling failed: {response.status_code} - {response.text}")
        
        data = response.json()
        status = data.get("status", "pending")
        
        if status == "Ready":
            request.status = "completed"
            request.result_url = data.get("result", {}).get("sample")
            request.completed_at = datetime.now()
            return True, request.result_url
        elif status == "Error":
            request.status = "error"
            return True, None
        else:
            request.status = "processing"
            return False, None

    def download_image(self, url: str, filepath: str) -> bool:
        """Download the generated image to a file"""
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        except Exception as e:
            print(f"Failed to download image: {e}")
            return False

    def get_generation_progress(self, request: GenerationRequest) -> int:
        """Estimate generation progress based on time elapsed"""
        if request.status == "completed":
            return 100
        elif request.status == "error":
            return -1
        
        elapsed = (datetime.now() - request.created_at).total_seconds()
        # Assume average generation takes 30 seconds
        progress = min(int((elapsed / 30) * 100), 95)
        return progress

    def encode_image(self, image_path: Union[str, Path]) -> str:
        """Encode an image file to base64 string"""
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Check file size (20MB limit)
        file_size = image_path.stat().st_size
        if file_size > 20 * 1024 * 1024:
            raise ValueError(f"Image file too large: {file_size / 1024 / 1024:.1f}MB (max 20MB)")
        
        # Open and potentially resize image if needed
        with Image.open(image_path) as img:
            # Check dimensions (20 megapixels limit)
            width, height = img.size
            megapixels = (width * height) / 1_000_000
            
            if megapixels > 20:
                # Calculate new dimensions to fit within 20MP
                scale = (20_000_000 / (width * height)) ** 0.5
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                print(f"Resized image from {width}x{height} to {new_width}x{new_height} to fit 20MP limit")
            
            # Convert to RGB if necessary
            if img.mode not in ('RGB', 'RGBA'):
                img = img.convert('RGB')
            
            # Save to bytes
            buffered = BytesIO()
            format = 'PNG' if img.mode == 'RGBA' else 'JPEG'
            img.save(buffered, format=format, quality=95)
            
            # Encode to base64
            img_bytes = buffered.getvalue()
            return base64.b64encode(img_bytes).decode('utf-8')

    def edit_image(self, prompt: str, input_image_path: Union[str, Path], 
                   aspect_ratio: str = "1:1", model: str = "flux-kontext-max") -> GenerationRequest:
        """Submit an image editing request to the BFL API"""
        try:
            # Encode the input image
            encoded_image = self.encode_image(input_image_path)
            
            response = requests.post(
                f'{self.base_url}/{model}',
                headers=self.headers,
                json={
                    'prompt': prompt,
                    'input_image': encoded_image,
                    'aspect_ratio': aspect_ratio
                }
            )
            
            if response.status_code != 200:
                raise Exception(f"API request failed: {response.status_code} - {response.text}")
            
            data = response.json()
            return GenerationRequest(
                id=data["id"],
                prompt=prompt,
                polling_url=data["polling_url"],
                input_image_path=str(input_image_path),
                request_type="edit"
            )
            
        except Exception as e:
            print(f"Error in edit_image: {e}")
            raise