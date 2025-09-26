import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from flux_client import GenerationRequest


@dataclass
class EditStep:
    step_number: int
    prompt: str
    input_image: str
    output_image: Optional[str]
    timestamp: str
    status: str  # "pending", "completed", "error"
    request_id: Optional[str] = None


@dataclass
class EditSession:
    session_id: str
    created_at: str
    original_image: str
    current_image: Optional[str]
    steps: List[EditStep]
    name: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "original_image": self.original_image,
            "current_image": self.current_image,
            "name": self.name,
            "steps": [asdict(step) for step in self.steps]
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'EditSession':
        steps = [EditStep(**step_data) for step_data in data.get("steps", [])]
        return cls(
            session_id=data["session_id"],
            created_at=data["created_at"],
            original_image=data["original_image"],
            current_image=data.get("current_image"),
            name=data.get("name"),
            steps=steps
        )


class EditSessionManager:
    def __init__(self, base_dir: str = "outputs/sessions"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_file = self.base_dir / "sessions.json"
        self.sessions: Dict[str, EditSession] = self._load_sessions()
        self.active_session: Optional[EditSession] = None
    
    def _load_sessions(self) -> Dict[str, EditSession]:
        """Load sessions from file"""
        if self.sessions_file.exists():
            with open(self.sessions_file, 'r') as f:
                data = json.load(f)
                return {
                    sid: EditSession.from_dict(sdata) 
                    for sid, sdata in data.items()
                }
        return {}
    
    def _save_sessions(self):
        """Save sessions to file"""
        data = {
            sid: session.to_dict() 
            for sid, session in self.sessions.items()
        }
        with open(self.sessions_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def create_session(self, original_image_path: str, name: Optional[str] = None) -> str:
        """Create a new edit session"""
        timestamp = datetime.now()
        session_id = timestamp.strftime("%Y%m%d_%H%M%S")
        
        # Create session directory
        session_dir = self.base_dir / session_id
        session_dir.mkdir(exist_ok=True)
        
        # Copy original image to session directory
        original_path = Path(original_image_path)
        if not original_path.exists():
            raise FileNotFoundError(f"Original image not found: {original_image_path}")
        
        dest_path = session_dir / f"00_original{original_path.suffix}"
        shutil.copy2(original_path, dest_path)
        
        # Create session
        session = EditSession(
            session_id=session_id,
            created_at=timestamp.isoformat(),
            original_image=str(dest_path),
            current_image=str(dest_path),
            steps=[],
            name=name
        )
        
        self.sessions[session_id] = session
        self.active_session = session
        self._save_sessions()
        
        return session_id
    
    def add_edit_step(self, session_id: str, prompt: str, request_id: str) -> EditStep:
        """Add a new edit step to a session"""
        session = self.sessions.get(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")
        
        step = EditStep(
            step_number=len(session.steps) + 1,
            prompt=prompt,
            input_image=session.current_image or session.original_image,
            output_image=None,
            timestamp=datetime.now().isoformat(),
            status="pending",
            request_id=request_id
        )
        
        session.steps.append(step)
        self._save_sessions()
        
        return step
    
    def complete_edit_step(self, session_id: str, request_id: str, output_path: str):
        """Mark an edit step as completed with the output image"""
        session = self.sessions.get(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")
        
        # Find the step with this request_id
        for step in session.steps:
            if step.request_id == request_id:
                # Copy output to session directory
                output_path_obj = Path(output_path)
                session_dir = self.base_dir / session_id
                dest_path = session_dir / f"{step.step_number:02d}_{output_path_obj.name}"
                
                if output_path_obj.exists():
                    shutil.copy2(output_path, dest_path)
                    step.output_image = str(dest_path)
                    step.status = "completed"
                    session.current_image = str(dest_path)
                else:
                    step.status = "error"
                
                self._save_sessions()
                return
        
        raise ValueError(f"Step with request_id {request_id} not found in session {session_id}")
    
    def get_session(self, session_id: str) -> Optional[EditSession]:
        """Get a specific session"""
        return self.sessions.get(session_id)
    
    def list_sessions(self) -> List[Dict[str, any]]:
        """List all sessions with summary info"""
        sessions_list = []
        for sid, session in self.sessions.items():
            completed_steps = sum(1 for s in session.steps if s.status == "completed")
            sessions_list.append({
                "session_id": sid,
                "name": session.name or "Unnamed",
                "created_at": session.created_at,
                "total_steps": len(session.steps),
                "completed_steps": completed_steps,
                "original_image": Path(session.original_image).name
            })
        
        # Sort by created_at descending
        sessions_list.sort(key=lambda x: x["created_at"], reverse=True)
        return sessions_list
    
    def set_active_session(self, session_id: str):
        """Set the active session for continued editing"""
        if session_id not in self.sessions:
            raise ValueError(f"Session not found: {session_id}")
        self.active_session = self.sessions[session_id]
    
    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        """Get the edit history for a session"""
        session = self.sessions.get(session_id)
        if not session:
            return []
        
        history = []
        
        # Add original
        history.append({
            "step": 0,
            "type": "original",
            "image": session.original_image,
            "prompt": "Original image"
        })
        
        # Add edit steps
        for step in session.steps:
            if step.status == "completed" and step.output_image:
                history.append({
                    "step": step.step_number,
                    "type": "edit",
                    "image": step.output_image,
                    "prompt": step.prompt
                })
        
        return history