import asyncio
import os
import sys
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

from flux_client import FluxClient
from queue_manager import QueueManager


console = Console()


class FluxCLI:
    def __init__(self):
        load_dotenv()
        
        try:
            self.client = FluxClient()
            self.queue_manager = QueueManager(self.client)
            self.queue_manager.set_status_callback(self.on_status_update)
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print("[yellow]Please set BFL_API_KEY environment variable[/yellow]")
            sys.exit(1)
        
        self.running = True
        self.current_status = None

    def on_status_update(self, status):
        """Called when queue status updates"""
        self.current_status = status

    def display_status(self):
        """Display current queue status"""
        if not self.current_status:
            console.print("[yellow]No requests yet[/yellow]")
            return
        
        status = self.current_status
        
        # Create status table
        table = Table(title="🎨 Generation Status")
        table.add_column("Type", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Details")
        
        # Queued
        queued_details = ", ".join([f"#{r['id']}" for r in status["requests"]["queued"][:3]])
        if len(status["requests"]["queued"]) > 3:
            queued_details += f" +{len(status['requests']['queued']) - 3} more"
        table.add_row("⏳ Queued", str(status["queued"]), queued_details or "-")
        
        # Active
        active_details = []
        for r in status["requests"]["active"]:
            active_details.append(f"#{r['id']} ({r['progress']}%)")
        table.add_row("🔄 Processing", str(status["active"]), ", ".join(active_details) or "-")
        
        # Completed
        completed_count = len(status["requests"]["completed"])
        recent = status["requests"]["completed"][-3:]
        completed_details = ", ".join([f"#{r['id']}" for r in recent])
        if completed_count > 3:
            completed_details = f"...{completed_details}"
        table.add_row("✅ Completed", str(status["completed"]), completed_details or "-")
        
        console.print(table)

    def display_help(self):
        """Display help information"""
        help_text = """
[bold cyan]FLUX Image Generator CLI Commands:[/bold cyan]

[bold]Generation:[/bold]
[yellow]Enter a prompt[/yellow] - Queue an image generation

[bold]Image Editing:[/bold]
[yellow]/edit <image_path>[/yellow] - Start editing an image
[yellow]/session list[/yellow] - List all edit sessions
[yellow]/session <id>[/yellow] - Continue editing session
[yellow]/session history <id>[/yellow] - Show session edit history

[bold]Status & Info:[/bold]
[yellow]/status[/yellow] - Show current generation status
[yellow]/history[/yellow] - Show recent completions
[yellow]/help[/yellow] - Show this help message

[bold]Control:[/bold]
[yellow]/quit[/yellow] or [yellow]/exit[/yellow] - Exit the application

[dim]Examples:
• A beautiful sunset over mountains
• /edit photo.jpg
• Change the sky to night time[/dim]
        """
        console.print(Panel(help_text, title="Help", border_style="blue"))

    def display_history(self):
        """Display detailed history of completed requests"""
        if not self.current_status or not self.current_status["requests"]["completed"]:
            console.print("[yellow]No completed requests yet[/yellow]")
            return
        
        table = Table(title="📜 Generation History (Last 10)")
        table.add_column("ID", style="cyan")
        table.add_column("Prompt", max_width=50)
        table.add_column("Status", justify="center")
        
        for req in self.current_status["requests"]["completed"][-10:]:
            status = "✅ Success" if req.get("url") else "❌ Failed"
            table.add_row(req["id"], req["prompt"], status)
        
        console.print(table)

    def display_sessions(self):
        """Display all edit sessions"""
        sessions = self.queue_manager.session_manager.list_sessions()
        
        if not sessions:
            console.print("[yellow]No edit sessions yet[/yellow]")
            return
        
        table = Table(title="📝 Edit Sessions")
        table.add_column("Session ID", style="cyan")
        table.add_column("Name")
        table.add_column("Created", style="dim")
        table.add_column("Steps", justify="center")
        table.add_column("Original Image")
        
        for session in sessions[:10]:  # Show last 10
            table.add_row(
                session["session_id"],
                session["name"],
                session["created_at"][:19],  # Trim to date/time
                f"{session['completed_steps']}/{session['total_steps']}",
                session["original_image"]
            )
        
        console.print(table)
        
    def display_session_history(self, session_id: str):
        """Display edit history for a specific session"""
        history = self.queue_manager.session_manager.get_session_history(session_id)
        
        if not history:
            console.print(f"[red]Session not found: {session_id}[/red]")
            return
        
        console.print(f"\n[bold]Edit History for Session: {session_id}[/bold]\n")
        
        for item in history:
            step_type = "🖼️  Original" if item["type"] == "original" else f"✏️  Edit {item['step']}"
            console.print(f"{step_type}: [cyan]{item['prompt']}[/cyan]")
            console.print(f"   Image: {Path(item['image']).name}\n")
    
    def set_active_session(self, session_id: str):
        """Set the active editing session"""
        try:
            self.queue_manager.session_manager.set_active_session(session_id)
            session = self.queue_manager.session_manager.get_session(session_id)
            console.print(f"[green]✓ Active session set to: {session_id}[/green]")
            console.print(f"Current image: {Path(session.current_image).name}")
            console.print("[dim]Enter edit prompts to continue modifying this image[/dim]")
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")

    async def process_input(self):
        """Process user input asynchronously"""
        while self.running:
            try:
                # Get input in a non-blocking way
                loop = asyncio.get_event_loop()
                user_input = await loop.run_in_executor(None, input, "\n> ")
                
                if not user_input.strip():
                    continue
                
                # Handle commands
                if user_input.startswith("/"):
                    parts = user_input.split(maxsplit=2)
                    command = parts[0].lower()
                    
                    if command in ["/quit", "/exit"]:
                        self.running = False
                        console.print("\n[yellow]Shutting down...[/yellow]")
                        break
                    elif command == "/status":
                        self.display_status()
                    elif command == "/help":
                        self.display_help()
                    elif command == "/history":
                        self.display_history()
                    elif command == "/edit" and len(parts) > 1:
                        # Start editing an image
                        image_path = " ".join(parts[1:])
                        if Path(image_path).exists():
                            session_id = self.queue_manager.session_manager.create_session(image_path)
                            self.queue_manager.session_manager.set_active_session(session_id)
                            console.print(f"[green]✓ Started edit session: {session_id}[/green]")
                            console.print(f"[dim]Enter edit prompts to modify this image[/dim]")
                        else:
                            console.print(f"[red]Image not found: {image_path}[/red]")
                    elif command == "/session":
                        if len(parts) > 1:
                            subcommand = parts[1].lower()
                            if subcommand == "list":
                                self.display_sessions()
                            elif subcommand == "history" and len(parts) > 2:
                                self.display_session_history(parts[2])
                            else:
                                # Set active session
                                self.set_active_session(parts[1])
                        else:
                            console.print("[yellow]Usage: /session list | /session <id> | /session history <id>[/yellow]")
                    else:
                        console.print(f"[red]Unknown command: {command}[/red]")
                else:
                    # Check if we have an active edit session
                    active_session = self.queue_manager.session_manager.active_session
                    if active_session:
                        # Add edit request
                        request_id = self.queue_manager.add_edit(
                            user_input, 
                            active_session.current_image,
                            session_id=active_session.session_id
                        )
                        console.print(f"[green]✏️  Edit #{request_id} queued for session {active_session.session_id}![/green]")
                    else:
                        # Add generation request
                        request_id = self.queue_manager.add_prompt(user_input)
                        console.print(f"[green]✨ Request #{request_id} queued![/green]")
                    
            except (KeyboardInterrupt, EOFError):
                self.running = False
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")

    async def run(self):
        """Main run loop"""
        console.print(Panel.fit(
            "🎨 [bold cyan]FLUX Image Generator CLI[/bold cyan]\n"
            "Enter prompts to generate images. Type [yellow]/help[/yellow] for commands.",
            border_style="cyan"
        ))
        
        # Start queue processing
        queue_task = asyncio.create_task(self.queue_manager.start_processing())
        
        # Start input processing
        input_task = asyncio.create_task(self.process_input())
        
        try:
            # Wait for either task to complete (input task will complete on quit)
            done, pending = await asyncio.wait(
                [queue_task, input_task],
                return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user[/yellow]")
        finally:
            await self.queue_manager.shutdown()


def main():
    """Entry point"""
    cli = FluxCLI()
    
    try:
        asyncio.run(cli.run())
    except KeyboardInterrupt:
        console.print("\n[yellow]Goodbye![/yellow]")
    except Exception as e:
        console.print(f"\n[red]Fatal error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()