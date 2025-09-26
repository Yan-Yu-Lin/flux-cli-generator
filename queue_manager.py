import asyncio
import aiohttp
from typing import Dict, List, Optional, Callable, Union
from datetime import datetime
from flux_client import FluxClient, GenerationRequest
import os
from pathlib import Path
from edit_session import EditSessionManager


class QueueManager:
    def __init__(self, flux_client: FluxClient, output_dir: str = "outputs"):
        self.client = flux_client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.queue: List[GenerationRequest] = []
        self.active_requests: Dict[str, GenerationRequest] = {}
        self.completed_requests: List[GenerationRequest] = []
        self.request_counter = 0
        
        self.status_callback: Optional[Callable] = None
        self.max_concurrent = 3
        self.polling_interval = 2  # seconds
        
        # Edit session manager
        self.session_manager = EditSessionManager()

    def set_status_callback(self, callback: Callable):
        """Set a callback function to be called when status changes"""
        self.status_callback = callback

    def add_prompt(self, prompt: str, aspect_ratio: str = "1:1") -> str:
        """Add a prompt to the queue and return request ID"""
        self.request_counter += 1
        request_id = f"req_{self.request_counter}"
        
        # Create a placeholder request that will be submitted later
        request = GenerationRequest(
            id=request_id,
            prompt=prompt,
            polling_url="",  # Will be filled when submitted
            status="queued",
            created_at=datetime.now()  # Set created_at now to track progress
        )
        
        self.queue.append(request)
        self._notify_status_change()
        return request_id

    def add_edit(self, prompt: str, input_image: Union[str, Path], 
                 session_id: Optional[str] = None, aspect_ratio: str = "1:1") -> str:
        """Add an image edit request to the queue"""
        self.request_counter += 1
        request_id = f"req_{self.request_counter}"
        
        # Create or use existing session
        if session_id:
            session = self.session_manager.get_session(session_id)
            if not session:
                raise ValueError(f"Session not found: {session_id}")
            # Use current image from session
            input_image = session.current_image
        else:
            # Create new session
            session_id = self.session_manager.create_session(str(input_image))
        
        # Create placeholder request with timestamp
        request = GenerationRequest(
            id=request_id,
            prompt=prompt,
            polling_url="",  # Will be filled when submitted
            status="queued",
            input_image_path=str(input_image),
            request_type="edit",
            created_at=datetime.now()  # Set created_at now to track progress
        )
        
        # Add to session (we'll update with real request ID later)
        request.session_id = session_id
        request.temp_id = request_id  # Store temporary ID
        
        self.queue.append(request)
        self._notify_status_change()
        return request_id

    def get_status(self) -> Dict:
        """Get current status of all requests"""
        return {
            "queued": len(self.queue),
            "active": len(self.active_requests),
            "completed": len(self.completed_requests),
            "requests": {
                "queued": [{"id": r.id, "prompt": r.prompt} for r in self.queue],
                "active": [{"id": r.id, "prompt": r.prompt, "progress": self.client.get_generation_progress(r)} 
                          for r in self.active_requests.values()],
                "completed": [{"id": r.id, "prompt": r.prompt, "url": r.result_url} 
                             for r in self.completed_requests[-10:]]  # Last 10
            }
        }

    async def start_processing(self):
        """Start the async processing loop"""
        tasks = []
        
        # Task to process queue
        tasks.append(asyncio.create_task(self._process_queue()))
        
        # Task to poll active requests
        tasks.append(asyncio.create_task(self._poll_active_requests()))
        
        await asyncio.gather(*tasks)

    async def _process_queue(self):
        """Process queued requests"""
        while True:
            if len(self.queue) > 0 and len(self.active_requests) < self.max_concurrent:
                request = self.queue.pop(0)
                
                try:
                    # Submit to API based on request type
                    if request.request_type == "edit":
                        api_request = self.client.edit_image(
                            request.prompt, 
                            request.input_image_path
                        )
                    else:
                        api_request = self.client.generate_image(request.prompt)
                    
                    # Keep the original request but update with API response data
                    old_id = request.id
                    request.id = api_request.id
                    request.polling_url = api_request.polling_url
                    request.status = "processing"
                    # Don't overwrite created_at if it already exists (for progress tracking)
                    if not hasattr(request, 'created_at') or request.created_at is None:
                        request.created_at = api_request.created_at
                    request.result_url = api_request.result_url
                    request.input_image_path = api_request.input_image_path
                    request.request_type = api_request.request_type
                    
                    # If this is an edit with a session, add the step now with the real ID
                    if hasattr(request, 'session_id') and hasattr(request, 'temp_id'):
                        self.session_manager.add_edit_step(request.session_id, request.prompt, request.id)
                    
                    # Store the updated original request
                    self.active_requests[request.id] = request
                    self._notify_status_change()
                    
                except Exception as e:
                    print(f"Failed to submit request: {e}")
                    request.status = "error"
                    self.completed_requests.append(request)
            
            await asyncio.sleep(0.5)

    async def _poll_active_requests(self):
        """Poll active requests for completion"""
        while True:
            for request_id in list(self.active_requests.keys()):
                request = self.active_requests.get(request_id)
                if not request:
                    continue
                
                try:
                    is_complete, result_url = self.client.poll_result(request)
                    
                    if is_complete:
                        self.active_requests.pop(request_id)
                        self.completed_requests.append(request)
                        
                        if result_url:
                            # Download image
                            filename = self._generate_filename(request)
                            filepath = self.output_dir / filename
                            
                            if self.client.download_image(result_url, str(filepath)):
                                print(f"\n✅ Request #{request_id} complete! Saved to: {filepath}")
                                
                                # Update edit session if this is an edit
                                if hasattr(request, 'session_id'):
                                    self.session_manager.complete_edit_step(
                                        request.session_id, 
                                        request_id, 
                                        str(filepath)
                                    )
                            else:
                                print(f"\n❌ Request #{request_id} failed to download")
                        else:
                            print(f"\n❌ Request #{request_id} failed: Generation error")
                        
                        self._notify_status_change()
                
                except Exception as e:
                    print(f"\nError polling request {request_id}: {e}")
            
            await asyncio.sleep(self.polling_interval)

    def _generate_filename(self, request: GenerationRequest) -> str:
        """Generate a filename for the image"""
        # Clean prompt for filename
        clean_prompt = "".join(c for c in request.prompt if c.isalnum() or c in " -_")[:50]
        clean_prompt = clean_prompt.replace(" ", "_")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.request_counter:03d}_{timestamp}_{clean_prompt}.jpg"

    def _notify_status_change(self):
        """Notify callback of status change"""
        if self.status_callback:
            self.status_callback(self.get_status())

    async def shutdown(self):
        """Graceful shutdown"""
        # Cancel remaining tasks
        try:
            current_task = asyncio.current_task()
            # Use asyncio.all_tasks() for Python 3.9+ or asyncio.Task.all_tasks() for older versions
            try:
                all_tasks = asyncio.all_tasks()
            except AttributeError:
                all_tasks = asyncio.Task.all_tasks()
            
            tasks = [task for task in all_tasks if task != current_task]
            
            for task in tasks:
                task.cancel()
            
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        except Exception:
            # If any error occurs during shutdown, ignore it
            pass