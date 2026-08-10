import QtQuick
import QtQuick.Controls.Basic
import ui

// A ComboBox whose dropdown is always at least as wide as its longest entry.
//
// The Basic style sizes the popup to the control, and every combo in the app has
// a fixed width, so any entry longer than the box was elided to "…" — the
// checkpoint rows ("best.pth · epoch 6 · loss 3.21") and the font labels were
// unreadable in the list you pick from. `implicitContentWidthPolicy` is the
// built-in measurement of the widest item; the popup binds to it while the
// closed control keeps whatever width its page laid out for it.
ComboBox {
    id: control
    font.family: Theme.fontFamily
    implicitContentWidthPolicy: ComboBox.WidestText
    popup.width: Math.max(control.width, control.implicitWidth)

    Connections {
        target: control.popup
        // A widened list on a right-anchored combo (all of Settings) would run
        // off the window and be clipped, trading one unreadable dropdown for
        // another. Slide it left by exactly the overflow, never past the left
        // edge. Recomputed on every open, so it survives resizes and scrolling.
        function onAboutToShow() {
            var left = control.mapToItem(null, 0, 0).x
            var overflow = left + control.popup.width + 12 - control.Window.width
            control.popup.x = overflow > 0 ? -Math.min(overflow, Math.max(0, left - 12)) : 0
        }
    }
}
