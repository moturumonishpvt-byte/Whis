"""Tkinter desktop window for WHIS."""

from __future__ import annotations

from dataclasses import is_dataclass, replace
import logging
from queue import Empty, Queue
import re
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter import filedialog
from typing import Callable, Optional

from app.ai.router import RoutingPolicy
from app.audio.speech_to_text import SpeechResult
from app.ui.facade import ChatReply, WHISApplication, sanitize_assistant_text
from app.ui.settings import UISettings

logger = logging.getLogger(__name__)
# Avoid treating numbered-list markers such as "1. " as sentence endings.
_SPEECH_SENTENCE_BOUNDARY = re.compile(r"(?<!\d)(?<=[.!?])\s+")
_NO_FINAL_ANSWER = "The model returned internal reasoning without a separate final answer."


def split_speech_sentences(text: str) -> tuple[str, ...]:
    """Split a cleaned answer into ordered, non-empty sentence-sized speech chunks."""
    return tuple(
        sentence
        for sentence in (part.strip() for part in _SPEECH_SENTENCE_BOUNDARY.split(text))
        if sentence
    )


def format_reply(reply: ChatReply) -> str:
    """Format a backend reply with concise model provenance."""
    provenance = reply.backend
    if reply.model_id:
        provenance = f"{provenance} · {reply.model_id}"
    return f"WHIS ({provenance}):\n{reply.text}"


class MainWindow:
    """Desktop presentation layer; all WHIS operations go through the facade."""

    def __init__(
        self,
        root: Optional[tk.Tk] = None,
        application: Optional[WHISApplication] = None,
    ) -> None:
        self.root = root if root is not None else tk.Tk()
        self.application = application or WHISApplication()
        self._events: Queue[tuple[str, object]] = Queue()
        self._cancel_event: Optional[threading.Event] = None
        self._busy = False
        self._voice_listening = False
        self._voice_finalizing = False
        self._voice_original_text = ""
        self._speech_active = False
        self._active_speech_cancel_event: Optional[threading.Event] = None
        self._speech_queue: Queue[tuple[tuple[str, ...], threading.Event]] = Queue()
        self._speech_queue_lock = threading.Lock()
        self._speech_worker_active = False
        self._closing = False
        self._closed = False
        self._workers: set[threading.Thread] = set()
        self._workers_lock = threading.Lock()
        self._memory_records: list[object] = []
        self._attachment_path: Optional[str] = None

        self.root.title("WHIS")
        self.root.geometry("920x680")
        self.root.minsize(640, 480)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._build_widgets()
        self._refresh_status()
        self.root.after(20, self._poll_events)
        if self.application.settings.tts_enabled:
            self._start_worker(self.application.warm_up_tts)
        if self.application.settings.voice_enabled:
            self._start_worker(self.application.warm_up_stt)

    def _build_widgets(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(12, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="WHIS", font=("Segoe UI", 18, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 16)
        )
        self.status_var = tk.StringVar()
        ttk.Label(
            header,
            textvariable=self.status_var,
            justify="left",
            wraplength=700,
        ).grid(row=0, column=1, sticky="w")
        ttk.Button(header, text="Memory", command=self.open_memory).grid(
            row=0, column=2, padx=(6, 0)
        )
        ttk.Button(header, text="Settings", command=self.open_settings).grid(
            row=0, column=3, padx=(6, 0)
        )

        conversation_frame = ttk.Frame(self.root, padding=(12, 0, 12, 8))
        conversation_frame.grid(row=1, column=0, sticky="nsew")
        conversation_frame.columnconfigure(0, weight=1)
        conversation_frame.rowconfigure(0, weight=1)
        self.conversation = tk.Text(
            conversation_frame,
            wrap="word",
            state="disabled",
            font=("Segoe UI", 11),
            padx=10,
            pady=8,
        )
        scrollbar = ttk.Scrollbar(
            conversation_frame,
            orient="vertical",
            command=self.conversation.yview,
        )
        self.conversation.configure(yscrollcommand=scrollbar.set)
        self.conversation.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.activity_var = tk.StringVar(value="Ready")
        ttk.Label(
            self.root,
            textvariable=self.activity_var,
            padding=(12, 2),
            anchor="w",
        ).grid(row=2, column=0, sticky="ew")

        controls = ttk.Frame(self.root, padding=(12, 8, 12, 12))
        controls.grid(row=3, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)
        self.input_var = tk.StringVar()
        self.input = ttk.Entry(controls, textvariable=self.input_var)
        self.input.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.input.bind("<Return>", self._on_return)
        self.model_mode_var = tk.StringVar(value="Auto")
        model_mode_widget = ttk.Combobox(
            controls,
            textvariable=self.model_mode_var,
            values=("Auto", "Manual"),
            state="readonly",
            width=8,
        )
        if hasattr(model_mode_widget, "grid") and hasattr(model_mode_widget, "tk"):
            model_mode_widget.grid(row=0, column=1, padx=4)
        if hasattr(self.model_mode_var, "trace_add"):
            self.model_mode_var.trace_add("write", self._refresh_attachment_support)
        try:
            from app.ai.model_manager import ModelRegistry
            registry = ModelRegistry()
            model_choices = [
                model.id
                for model in registry.enabled_models()
                if registry.resolve_model_path(model.id).is_file()
            ]
        except Exception:
            model_choices = []
        self.manual_model_var = tk.StringVar(
            value=self.application.settings.manual_model_id
            if getattr(self.application.settings, "manual_model_id", "")
            else ("lfm2.5-230m" if "lfm2.5-230m" in model_choices else "")
        )
        manual_model_widget = ttk.Combobox(
            controls,
            textvariable=self.manual_model_var,
            values=tuple(model_choices),
            state="readonly",
            width=18,
        )
        if hasattr(manual_model_widget, "grid") and hasattr(manual_model_widget, "tk"):
            manual_model_widget.grid(row=0, column=2, padx=4)
        if hasattr(self.manual_model_var, "trace_add"):
            self.manual_model_var.trace_add("write", self._refresh_attachment_support)
        self.agent_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Agent", variable=self.agent_var).grid(
            row=0, column=3, padx=4
        )
        self.attach_button = ttk.Button(
            controls,
            text="📎 Attach",
            command=self._choose_attachment,
            state="disabled",
        )
        self.attach_button.grid(row=0, column=4, padx=4)
        self.voice_button = ttk.Button(
            controls, text="🎤 Voice", command=self.start_voice_input
        )
        self.voice_button.grid(row=0, column=5, padx=4)
        self.stop_button = ttk.Button(
            controls, text="Stop", command=self.cancel_request, state="disabled"
        )
        self.stop_button.grid(row=0, column=6, padx=4)
        self.send_button = ttk.Button(controls, text="Send", command=self.send)
        self.send_button.grid(row=0, column=7, padx=(4, 0))

    def _on_return(self, _event: tk.Event) -> str:
        self.send()
        return "break"

    def _choose_attachment(self) -> None:
        model_id = self.manual_model_var.get().strip()
        if self.model_mode_var.get() != "Manual" or not model_id:
            messagebox.showwarning("WHIS", "Select a vision or OCR model in Manual mode first.")
            return
        try:
            from app.ai.model_manager import ModelRegistry
            model = ModelRegistry().get(model_id)
            if "vision" not in model.capabilities and "ocr" not in model.capabilities:
                messagebox.showwarning(
                    "WHIS",
                    f"{model.display_name} is text-only and does not support image attachments.",
                )
                return
        except Exception as exc:
            messagebox.showerror("WHIS", str(exc))
            return
        path = filedialog.askopenfilename(
            title="Attach an image",
            filetypes=[
                ("Supported images", "*.bmp *.png *.jpg *.jpeg *.gif *.webp *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            from app.vision.image import validate_image
            resolved = validate_image(path)
            if resolved.stat().st_size > 20 * 1024 * 1024:
                messagebox.showerror("WHIS", "Image exceeds the 20 MB size limit.")
                return
            self._attachment_path = str(resolved)
            self.attach_button.configure(text="📎 Attached")
        except Exception as exc:
            messagebox.showerror("WHIS", str(exc))

    def _refresh_attachment_support(self, *_args: object) -> None:
        if self.model_mode_var.get() != "Manual":
            self.attach_button.configure(state="disabled")
            self._attachment_path = None
            self.attach_button.configure(text="📎 Attach")
            return
        model_id = self.manual_model_var.get().strip()
        try:
            from app.ai.model_manager import ModelRegistry
            model = ModelRegistry().get(model_id)
            multimodal = "vision" in model.capabilities or "ocr" in model.capabilities
            self.attach_button.configure(state="normal" if multimodal else "disabled")
            if not multimodal:
                self._attachment_path = None
                self.attach_button.configure(text="📎 Attach")
        except Exception:
            self.attach_button.configure(state="disabled")

    def _append_conversation(self, text: str) -> None:
        self.conversation.configure(state="normal")
        if self.conversation.get("1.0", "end-1c"):
            self.conversation.insert("end", "\n\n")
        self.conversation.insert("end", text)
        self.conversation.configure(state="disabled")
        self.conversation.see("end")

    def send(self) -> None:
        prompt = self.input_var.get().strip()
        if not prompt or self._busy or self._closing:
            return
        self.input_var.set("")
        self._append_conversation(f"You:\n{prompt}")
        manual_mode = self.model_mode_var.get() == "Manual"
        manual_model_id = self.manual_model_var.get().strip()
        if manual_mode and not manual_model_id:
            self._append_conversation("WHIS:\nSelect a model before using Manual mode.")
            return
        if self._attachment_path and manual_mode:
            try:
                from app.ai.model_manager import ModelRegistry
                model = ModelRegistry().get(manual_model_id)
                if "vision" not in model.capabilities and "ocr" not in model.capabilities:
                    self._append_conversation("WHIS:\nThe selected model is text-only; remove the attachment.")
                    return
            except Exception as exc:
                self._append_conversation(f"WHIS:\nAttachment validation failed: {exc}")
                return
        if manual_model_id:
            try:
                current = self.application.settings
                from dataclasses import replace
                updated = replace(
                    current,
                    manual_model_id=manual_model_id,
                )
                self.application.settings_store.save(updated)
                self.application.settings = updated
            except Exception:
                logger.exception("Failed to persist manual model selection.")
        self._start_request(
            prompt,
            use_agent=self.agent_var.get(),
            confirmed=False,
            manual_mode=manual_mode,
            manual_model_id=manual_model_id,
        )

    def _start_request(
        self,
        prompt: str,
        use_agent: bool,
        confirmed: bool,
        manual_mode: bool = False,
        manual_model_id: str = "",
    ) -> None:
        self._busy = True
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self.send_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.activity_var.set("Planning..." if use_agent else "Working...")

        def worker() -> None:
            try:
                if use_agent:
                    reply = self.application.run_agent(
                        prompt,
                        confirmed=confirmed,
                        cancel_event=cancel_event,
                        activity_callback=lambda activity: self._events.put(
                            ("activity", activity)
                        ),
                    )
                else:
                    if manual_mode and self._attachment_path:
                        try:
                            from app.vision import VisionEngine
                            from app.ai.model_manager import ModelRegistry
                            model = manual_model_id
                            if "ocr" in ModelRegistry().get(model).capabilities:
                                result = VisionEngine().extract_text(
                                    self._attachment_path,
                                    engine="glm",
                                    use_server=self.application.settings.use_server,
                                )
                            else:
                                result = VisionEngine().understand_image(
                                    self._attachment_path,
                                    prompt,
                                    use_server=self.application.settings.use_server,
                                )
                            reply = ChatReply(
                                text=result.text or result.error or "No image result was produced.",
                                backend="local",
                                model_id=model,
                                elapsed_seconds=result.elapsed_seconds,
                                success=result.success,
                            )
                        except Exception as exc:
                            reply = ChatReply(
                                text=f"Image inference failed: {exc}",
                                backend="local",
                                model_id=manual_model_id,
                                elapsed_seconds=0,
                                success=False,
                            )
                    else:
                        if manual_mode:
                            reply = self.application.chat(
                                prompt,
                                model_id=manual_model_id,
                                manual_mode=True,
                            )
                        else:
                            reply = self.application.chat(prompt)
                    if manual_mode and self._attachment_path:
                        self._attachment_path = None
                        self.root.after(0, lambda: self.attach_button.configure(text="📎 Attach"))
                self._events.put(("reply", (prompt, use_agent, reply, cancel_event)))
            except Exception:
                logger.exception("WHIS request failed.")
                self._events.put(("error", "Request failed. Check the WHIS log for details."))

        self._start_worker(worker)

    def _queue_speech(self, text: str) -> None:
        if not text.strip() or text == _NO_FINAL_ANSWER:
            return
        sentences = split_speech_sentences(text)
        if not sentences:
            return
        cancel_event = threading.Event()
        with self._speech_queue_lock:
            self._speech_queue.put((sentences, cancel_event))
            if self._speech_worker_active:
                return
            self._speech_worker_active = True
            self._start_worker(self._drain_speech_queue)

    def _drain_speech_queue(self) -> None:
        while True:
            try:
                sentences, cancel_event = self._speech_queue.get_nowait()
            except Empty:
                with self._speech_queue_lock:
                    if self._speech_queue.empty():
                        self._speech_worker_active = False
                        self._active_speech_cancel_event = None
                        return
                continue

            with self._speech_queue_lock:
                self._active_speech_cancel_event = cancel_event
            succeeded = True
            error: Optional[str] = None
            self._events.put(("speech_started", None))
            if cancel_event.is_set():
                succeeded = False
                error = "Speech was cancelled."
            else:
                try:
                    result = self.application.speak_sentences(sentences)
                    succeeded = result.success
                    error = result.error
                except Exception:
                    logger.exception("WHIS voice output failed.")
                    succeeded = False
                    error = "Speech failed."
            self._events.put(("speech", (succeeded, error)))
            self._speech_queue.task_done()
            with self._speech_queue_lock:
                if self._active_speech_cancel_event is cancel_event:
                    self._active_speech_cancel_event = None

    def start_voice_input(self) -> None:
        if self._voice_listening:
            self.stop_voice_input()
            return
        if self._voice_finalizing:
            return
        if self._busy or self._closing:
            return
        if not self.application.settings.voice_enabled:
            messagebox.showinfo("Voice input", "Voice input is disabled in Settings.", parent=self.root)
            return
        self._busy = True
        self._voice_listening = True
        self._voice_original_text = self.input_var.get()
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self.send_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.voice_button.configure(text="■ Stop listening", state="normal")
        self.activity_var.set("Starting microphone...")
        try:
            self.application.start_listening(
                on_partial=lambda text: self._events.put(
                    ("partial_transcription", (cancel_event, text))
                ),
                on_complete=lambda result: self._events.put(
                    ("transcription", (result, cancel_event))
                ),
                on_started=lambda: self._events.put(
                    ("listening_started", cancel_event)
                ),
            )
        except Exception as exc:
            logger.exception("WHIS live speech transcription could not start.")
            self._events.put((
                "transcription",
                (
                    SpeechResult(
                        success=False,
                        backend="whisper.cpp",
                        error=f"Could not start live transcription: {exc}",
                    ),
                    cancel_event,
                ),
            ))

    def stop_voice_input(self) -> None:
        """Stop microphone capture and finalize, preserving the current partial."""
        if not self._voice_listening or self._voice_finalizing:
            return
        self._voice_listening = False
        self._voice_finalizing = True
        self.voice_button.configure(text="Finalizing...", state="disabled")
        self.activity_var.set("Finalizing transcription...")
        self.application.stop_listening()

    def cancel_request(self) -> None:
        if self._voice_listening or self._voice_finalizing:
            if self._cancel_event is not None:
                self._cancel_event.set()
            self.application.cancel_listening()
            self.input_var.set(self._voice_original_text)
            self._finish_request(self._cancel_event)
            self.activity_var.set("Listening canceled")
            return
        if self._speech_active:
            self._stop_speech_nonblocking()
            self._speech_active = False
            self.activity_var.set("Speech stopped")
            if not self._busy:
                self.stop_button.configure(state="disabled")
            return
        if self._cancel_event is None or not self._busy:
            return
        self._cancel_event.set()
        self._stop_speech_nonblocking()
        self.activity_var.set("Cancel requested; waiting for the current backend call to finish...")
        self.stop_button.configure(state="disabled")

    def _stop_speech_nonblocking(self) -> None:
        with self._speech_queue_lock:
            if self._active_speech_cancel_event is not None:
                self._active_speech_cancel_event.set()
            while True:
                try:
                    _, queued_cancel = self._speech_queue.get_nowait()
                except Empty:
                    break
                queued_cancel.set()
                self._speech_queue.task_done()
        self._start_worker(self.application.stop_speaking)

    def _start_worker(self, target: Callable[[], None]) -> None:
        def run() -> None:
            try:
                target()
            finally:
                current = threading.current_thread()
                with self._workers_lock:
                    self._workers.discard(current)

        thread = threading.Thread(target=run, name="whis-ui-worker", daemon=False)
        with self._workers_lock:
            self._workers.add(thread)
        thread.start()

    def _poll_events(self) -> None:
        if self._closing:
            return
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "reply":
                    prompt, use_agent, reply, cancel_event = payload
                    self._handle_reply(prompt, use_agent, reply, cancel_event)
                elif kind == "error":
                    self._finish_request()
                    self._append_conversation(f"WHIS:\n{payload}")
                    self.activity_var.set("Request failed")
                elif kind == "transcription":
                    result, cancel_event = payload
                    if cancel_event is not self._cancel_event:
                        continue
                    if cancel_event.is_set():
                        self.activity_var.set("Listening canceled")
                    elif result.success and result.text:
                        self.input_var.set(result.text)
                        self.input.focus_set()
                        self.activity_var.set(f"Final transcript with {result.backend}")
                    else:
                        self.activity_var.set("Transcription unavailable")
                        detail = result.limitation or result.error or "No speech was recognized."
                        messagebox.showinfo("Voice input unavailable", detail, parent=self.root)
                    self._finish_request(cancel_event)
                elif kind == "listening_started":
                    if payload is self._cancel_event and self._voice_listening:
                        self.activity_var.set("Listening...")
                elif kind == "partial_transcription":
                    cancel_event, text = payload
                    if (
                        cancel_event is self._cancel_event
                        and not cancel_event.is_set()
                        and (self._voice_listening or self._voice_finalizing)
                    ):
                        self.input_var.set(text)
                elif kind == "speech":
                    speech_success, speech_error = payload
                    self._speech_active = False
                    if not self._busy:
                        self.stop_button.configure(state="disabled")
                    if speech_error == "Speech was cancelled.":
                        self.activity_var.set("Speech stopped")
                    else:
                        self.activity_var.set(
                            "Voice response played"
                            if speech_success
                            else "Voice response failed"
                        )
                elif kind == "speech_started":
                    self._speech_active = True
                    self.stop_button.configure(state="normal")
                    self.activity_var.set("Preparing voice response...")
                elif kind == "activity":
                    self.activity_var.set(str(payload))
                    self._refresh_status()
                if kind in {"reply", "error", "transcription"}:
                    self._refresh_status()
        except Empty:
            pass
        self.root.after(20, self._poll_events)

    def _handle_reply(
        self,
        prompt: str,
        use_agent: bool,
        reply: ChatReply,
        cancel_event: threading.Event,
    ) -> None:
        clean_text = sanitize_assistant_text(reply.text)
        if clean_text != getattr(reply, "text", None) and is_dataclass(reply):
            reply = replace(reply, text=clean_text)
        cancellation_requested = cancel_event.is_set()
        if cancellation_requested and not use_agent:
            self._append_conversation("WHIS:\nRequest canceled; the backend call completed in the background.")
            self.activity_var.set("Canceled")
            self._finish_request(cancel_event)
            return
        if reply.requires_confirmation and self.application.settings.confirm_agent_actions:
            accepted = messagebox.askyesno(
                "Confirmation required",
                "WHIS needs your confirmation before executing this action. Continue?",
                parent=self.root,
            )
            if accepted:
                self._start_request(prompt, use_agent=True, confirmed=True)
                return
        self._append_conversation(format_reply(reply))
        if (
            reply.success
            and self.application.settings.tts_enabled
            and not cancellation_requested
            and reply.text != _NO_FINAL_ANSWER
        ):
            self._queue_speech(reply.text)
        if reply.activities:
            self.activity_var.set(" → ".join(reply.activities))
        elif reply.success:
            self.activity_var.set(f"Completed via {reply.backend}")
        else:
            self.activity_var.set("Agent action blocked or failed")
        if cancellation_requested:
            self.activity_var.set(
                f"Cancellation requested; in-progress action may have finished. {self.activity_var.get()}"
            )
        self._finish_request(cancel_event)

    def _finish_request(self, cancel_event: Optional[threading.Event] = None) -> None:
        if cancel_event is not None and cancel_event is not self._cancel_event:
            return
        self._busy = False
        self._voice_listening = False
        self._voice_finalizing = False
        self._cancel_event = None
        self.voice_button.configure(text="🎤 Voice", state="normal")
        self.send_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _refresh_status(self) -> None:
        try:
            status = self.application.status()
            self.status_var.set(
                f"Model: {status['model']}  ·  Route: {status['routing']}  ·  "
                f"Cloud: {status['cloud']}  ·  Memory: {status['memory']}  ·  "
                f"Agent: {status['agent']}  ·  Audio: {status['audio']}"
            )
        except Exception:
            logger.exception("Could not refresh WHIS status.")
            self.status_var.set("Status unavailable; check the WHIS log.")

    def open_memory(self) -> None:
        try:
            summary = self.application.memory_summary()
        except Exception:
            logger.exception("Could not list WHIS memories.")
            messagebox.showerror("Memory", "Could not load memories. Check the WHIS log.", parent=self.root)
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(f"WHIS Memory ({summary.total})")
        dialog.geometry("520x360")
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        listing = tk.Listbox(dialog, exportselection=False)
        listing.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self._memory_records = list(summary.records)
        for record in self._memory_records:
            listing.insert("end", f"[{record.category.value}] {record.content[:120]}")
        count_var = tk.StringVar(value=f"{summary.total} memories stored")

        def delete_selected() -> None:
            selection = listing.curselection()
            if not selection:
                return
            record = self._memory_records[selection[0]]
            try:
                if self.application.delete_memory(record.id):
                    self.open_memory_refresh(dialog, listing, count_var)
                else:
                    messagebox.showinfo("Memory", "That memory was already removed.", parent=dialog)
            except Exception:
                logger.exception("Could not delete WHIS memory.")
                messagebox.showerror("Memory", "Could not delete memory. Check the WHIS log.", parent=dialog)

        ttk.Button(dialog, text="Delete selected", command=delete_selected).grid(
            row=1, column=0, sticky="e", padx=10, pady=(0, 10)
        )
        ttk.Label(dialog, textvariable=count_var).grid(
            row=2, column=0, sticky="w", padx=10, pady=(0, 10)
        )

    def open_memory_refresh(
        self,
        dialog: tk.Toplevel,
        listing: tk.Listbox,
        count_var: tk.StringVar,
    ) -> None:
        summary = self.application.memory_summary()
        self._memory_records = list(summary.records)
        listing.delete(0, "end")
        for record in self._memory_records:
            listing.insert("end", f"[{record.category.value}] {record.content[:120]}")
        dialog.title(f"WHIS Memory ({summary.total})")
        count_var.set(f"{summary.total} memories stored")
        self._refresh_status()

    def open_settings(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("WHIS Settings")
        dialog.resizable(False, False)
        current = self.application.settings
        routing_var = tk.StringVar(value=current.routing_mode)
        voice_var = tk.BooleanVar(value=current.voice_enabled)
        tts_var = tk.BooleanVar(value=current.tts_enabled)
        confirm_var = tk.BooleanVar(value=current.confirm_agent_actions)
        cloud_var = tk.BooleanVar(value=current.cloud_enabled)

        ttk.Label(dialog, text="Routing mode").grid(row=0, column=0, sticky="w", padx=12, pady=8)
        routing = ttk.Combobox(
            dialog,
            textvariable=routing_var,
            values=tuple(policy.value for policy in RoutingPolicy),
            state="readonly",
        )
        routing.grid(row=0, column=1, sticky="ew", padx=12, pady=8)
        ttk.Checkbutton(dialog, text="Voice input enabled", variable=voice_var).grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12, pady=4
        )
        ttk.Checkbutton(dialog, text="Speak responses (TTS)", variable=tts_var).grid(
            row=2, column=0, columnspan=2, sticky="w", padx=12, pady=4
        )
        ttk.Checkbutton(dialog, text="Ask before confirmed agent actions", variable=confirm_var).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=12, pady=4
        )
        ttk.Checkbutton(dialog, text="Cloud routing enabled", variable=cloud_var).grid(
            row=4, column=0, columnspan=2, sticky="w", padx=12, pady=4
        )
        ttk.Label(
            dialog,
            text="Tool permissions remain enforced by WHIS; required confirmations cannot be bypassed.",
            wraplength=390,
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=12, pady=8)

        def save_settings() -> None:
            try:
                self.application.update_settings(
                    UISettings(
                        routing_mode=routing_var.get(),
                        voice_enabled=voice_var.get(),
                        tts_enabled=tts_var.get(),
                        confirm_agent_actions=confirm_var.get(),
                        cloud_enabled=cloud_var.get(),
                    )
                )
            except Exception:
                logger.exception("Could not save WHIS settings.")
                messagebox.showerror("Settings", "Could not save settings. Check the WHIS log.", parent=dialog)
                return
            self._refresh_status()
            dialog.destroy()

        ttk.Button(dialog, text="Save", command=save_settings).grid(
            row=6, column=1, sticky="e", padx=12, pady=12
        )

    def _close_application(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.application.close()

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        self.application.cancel_listening()
        self._start_worker(lambda: self.application.cancel_listening(wait=True))
        self._stop_speech_nonblocking()
        self.activity_var.set("Closing after the current backend operation finishes...")
        self._finish_close_when_idle()

    def _finish_close_when_idle(self) -> None:
        with self._workers_lock:
            has_workers = bool(self._workers)
        if has_workers:
            self.root.after(100, self._finish_close_when_idle)
            return
        self._close_application()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    MainWindow().run()


if __name__ == "__main__":
    main()
