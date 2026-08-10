import QtQuick
import QtQuick.Controls.Basic
import ui

// Themed checkbox — the Basic style's default indicator is invisible on this
// app's dark background. Same visual as the inline AdvCheck in
// HyperparametersStep.qml, lifted out for reuse (no paramKey/push wiring).
CheckBox {
    id: cb
    indicator: Rectangle {
        implicitWidth: 22; implicitHeight: 22; radius: 5
        x: 0; y: cb.height / 2 - height / 2
        color: cb.checked ? Theme.accent : Theme.surface
        border.color: cb.checked ? Theme.accent : Theme.textMuted
        border.width: 1
        Text { font.family: Theme.fontFamily; anchors.centerIn: parent; visible: cb.checked
               text: "✓"; color: Theme.onAccent; font.bold: true }
    }
    contentItem: Text {
        font.family: Theme.fontFamily
        text: cb.text; color: Theme.textPrimary
        font.pixelSize: Theme.fontBody
        leftPadding: cb.indicator.width + 8
        verticalAlignment: Text.AlignVCenter
    }
}
