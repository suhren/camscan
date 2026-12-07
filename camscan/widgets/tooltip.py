"""
Extra widgets and interface elements used by the application.
"""

import tkinter as tk
import typing as t

import customtkinter as ctk


class Tooltip:
    """
    A tooltip that is shown when the mouse cursors hovers over a widget for some
    time, and then disappears when the mouse cursors leaves.
    :param widget: Widget that should show the tooltip when hovered over
    :param text: Text which is shown in the tooltip
    :param x_offset: Horizontal distance from the cursor and the top left corner of the tooltip
    :param y_offset: Horizontal distance from the cursor and the top left corner of the tooltip
    :param font_size: Font size of the text in the tooltip
    :param padx: Horizontal padding of the text inside the tooltip
    :param pady: Vertical padding of the text inside the tooltip
    :param wraplength: Horizontal pixel width of the text to wrap around
    :param display_delay: Time to wait before showing the tooltip when hovering
    """

    def __init__(
        self,
        widget: ctk.CTkBaseClass,
        text: str,
        x_offset: int = 16,
        y_offset: int = 16,
        font_size: int = 14,
        padx: int = 10,
        pady: int = 5,
        wraplength: int = 200,
        display_delay: float = 0.5,
    ):
        self.widget = widget
        self.text = text
        self.x_offset = x_offset
        self.y_offset = y_offset
        self.font_size = font_size
        self.padx = padx
        self.pady = pady
        self.wraplength = wraplength

        # We require a minimum delay for the code to work properly
        self.display_delay_ms = round(1000 * max(display_delay, 0.05))

        # Bind events to the widget when the cursor enters or leaves
        self.widget.bind("<Enter>", self._enter)
        self.widget.bind("<Leave>", self._leave)

        # Some widgets, like the CTk.CheckBox, have child elements like a canvas
        # that also receive <Enter>/<Leave> events. Bind those too so moving
        # between a widget and its children does not flicker the tooltip.
        for child in self.widget.winfo_children():
            child.bind("<Enter>", self._enter, add="+")
            child.bind("<Leave>", self._leave, add="+")

        # Variable keeping track of if the tooltip is currently showing
        self.showing: bool = False
        # Reference to the created tooltip window
        self.window: ctk.CTkToplevel | None = None
        # Reference to the periodic visibility check job
        self._check_job: str | None = None

    def _is_pointer_over_widget(self) -> bool:
        """
        Check if the pointer is currently over the widget or any of its
        descendants. Walks up the widget hierarchy dynamically instead of
        using a cached children list, so it stays correct even if the widget
        structure changes after init.
        """
        x, y = self.widget.winfo_pointerxy()
        w = self.widget.winfo_containing(x, y)
        while w is not None:
            if w == self.widget:
                return True
            w = w.master
        return False

    def _enter(self, _: t.Any) -> None:
        """
        Callback function for when the cursor enters the widget, or potentially
        one of its children.
        NOTE: If the cursor moves quickly, it seems that the <Leave> event can
        trigger before the <Enter> event. This will lead to problems where we
        might try to first destroy the old tooltip window, and then create a new
        one. This produces a tooltip that will not disappear until the user
        hovers over the widget again. This is handled here though, since we
        introduce a delay before showing the window and double-check that the
        cursor is still hovering above the widget.
        NOTE: This function might be called at the same time by parallel event
        triggers, which can cause multiple Tooltip windows to spawn. For that
        reason, we need to set the 'showing' variable to prevent additional
        events from triggering until the window has been shown.
        """

        def _enter_delayed() -> None:
            # We only want to show the tooltip if it is not already showing
            if not self.showing and self._is_pointer_over_widget():
                self.show()

        self.widget.after(ms=self.display_delay_ms, func=_enter_delayed)

    def _leave(self, _: t.Any) -> None:
        """
        Callback function for when the cursor leaves the widget, or potentially
        one of its children.
        """
        # If there is no current tooltip window open, simply return
        if not self.window:
            return

        # If the pointer is still over the widget or one of its descendants
        # (e.g. moving from a button's label to its canvas), keep the tooltip.
        if self._is_pointer_over_widget():
            return

        # Otherwise, the cursor has left the widget and we hide the tooltip
        self.hide()

    def _start_visibility_check(self) -> None:
        """
        Start a periodic check that hides the tooltip if the pointer is no
        longer over the widget. This handles cases where <Leave> does not
        fire — e.g. when the window is moved under a stationary cursor, or
        when child widgets are re-packed and change position.
        """
        self._cancel_visibility_check()

        def _check() -> None:
            if self.window is not None and not self._is_pointer_over_widget():
                self.hide()
            if self.window is not None:
                self._check_job = self.widget.after(200, _check)

        self._check_job = self.widget.after(200, _check)

    def _cancel_visibility_check(self) -> None:
        """Cancel the periodic visibility check if it is running."""
        if self._check_job is not None:
            self.widget.after_cancel(self._check_job)
            self._check_job = None

    def show(self) -> None:
        """
        Show the tooltip by creating a new TopLevel window and place it at an
        offset from the current cursor position.
        """
        # Set the 'showing' variable to True to prevent further show attempts
        self.showing = True

        # This is only a Tooltip window, so instruct window manager to ignore it
        window = ctk.CTkToplevel(self.widget)
        window.wm_overrideredirect(1)

        # Set the window position to the cursor with the offset
        # Geometry (position) can be set using "<width>x<height>+<x>+<y>"
        px, py = self.widget.winfo_pointerxy()
        x = px + self.x_offset
        y = py + self.y_offset
        window.wm_geometry(f"+{x}+{y}")

        # Create the label element and pack it
        label = ctk.CTkLabel(
            window,
            text=self.text,
            justify=tk.LEFT,
            font=ctk.CTkFont(size=self.font_size),
            wraplength=self.wraplength,
        )
        label.pack(padx=self.padx, pady=self.pady)

        # Update Tooltip window to ensure it has correct position and size
        window.update()

        # Get the tooltip window position and size
        tt_x = window.winfo_rootx()
        tt_y = window.winfo_rooty()
        # It is not reliable to use winfo_width or winfo_height on the window
        # so we manually calculate the size of the label with its padding
        tt_w = label.winfo_width() + self.padx * 2
        tt_h = label.winfo_height() + self.pady * 2

        # Get position and size of the toplevel window containing the widget
        # that triggered the tooltip
        tl_window = self.widget.winfo_toplevel()
        tl_x = tl_window.winfo_rootx()
        tl_y = tl_window.winfo_rooty()
        tl_w = tl_window.winfo_width()
        tl_h = tl_window.winfo_height()

        # If the tooltip is too far to the right, snap it back to the left
        if tt_x + tt_w > tl_x + tl_w:
            tt_x = tl_x + tl_w - tt_w

        # If the tooltip is too far to down, snap it back to the bottom
        if tt_y + tt_h > tl_y + tl_h:
            tt_y = tl_y + tl_h - tt_h

        # If the tooltip is too far to the left, snap it back to the right
        tt_x = max(tt_x, tl_x)

        # If the tooltip is too far up, snap it back down
        tt_y = max(tt_y, tl_y)

        # Final check: The tooltip window is not allowed to be on top of the
        # cursor, so move it down a bit if that happens
        if (tt_x <= px <= tt_x + tt_w) and (tt_y <= py <= tt_y + tt_h):
            tt_y = py + 16

        # Set the new position of the tooltip window
        window.wm_geometry(f"+{tt_x}+{tt_y}")

        # Update the reference variable that keeps track of the tooltip window
        self.window = window

        # Start periodic check to hide the tooltip if the pointer moves away
        # without a <Leave> event firing (e.g. window moved under cursor)
        self._start_visibility_check()

    def hide(self) -> None:
        """
        Hide the tooltip window.
        """
        self._cancel_visibility_check()
        # Destroy the actual CTkToplevel object to remove the window
        if self.window is not None:
            self.window.destroy()
        self.widget.update()
        # Update references in this class to allow a new tooltip to be created
        self.window = None
        self.showing = False
