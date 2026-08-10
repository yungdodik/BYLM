import QtQuick
import QtQuick.Controls.Basic
import ui

// PreviewPane — renders newProjectVM.preview for whichever wizard step is
// showing. One pane for every step: the VM publishes a single `preview` map and
// this shows whichever fields are populated (see NewProjectVM.refreshPreview).
//
//   lines          -> label/value rows (estimates, samples, token counts)
//   before + after -> side-by-side text panes (the preprocessing diff)
//   note           -> a plain-language sentence underneath
Rectangle {
    id: root

    property var payload: ({})
    readonly property bool hasDiff: (payload.before || "").length > 0
    readonly property var rows: payload.lines || []

    implicitHeight: 200
    radius: Theme.radius
    color: Theme.surface
    border.color: Theme.surfaceAlt
    border.width: 1

    Text {
        font.family: Theme.fontFamily
        id: title
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.margins: 12
        text: "Preview"
        color: Theme.textMuted
        font.pixelSize: Theme.fontSmall
        font.bold: true
    }

    BusyIndicator {
        anchors.centerIn: parent
        // Hidden while a download runs — the bottom strip's bar is the progress
        // readout then, and a spinner beside it says nothing extra.
        running: root.payload.busy === true
                 && !((typeof downloads !== "undefined") && downloads !== null && downloads.active)
        visible: running
        width: 36; height: 36
    }

    Text {
        font.family: Theme.fontFamily
        anchors.centerIn: parent
        width: parent.width - 32
        wrapMode: Text.WordWrap
        horizontalAlignment: Text.AlignHCenter
        visible: (root.payload.error || "").length > 0
        text: "⚠ " + (root.payload.error || "")
        color: "#e06c6c"
        font.pixelSize: Theme.fontSmall
    }

    // ---- label/value rows ----
    Flickable {
        anchors.top: title.bottom
        anchors.topMargin: 8
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: noteText.top
        anchors.margins: 12
        clip: true
        contentHeight: rowCol.height
        visible: !root.hasDiff && root.payload.busy !== true
                 && (root.payload.error || "").length === 0

        Column {
            id: rowCol
            width: parent.width
            spacing: 8

            Repeater {
                model: root.rows
                delegate: Column {
                    required property var modelData
                    width: rowCol.width
                    spacing: 2
                    Text {
                        font.family: Theme.fontFamily
                        text: modelData.label
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall - 1
                    }
                    Text {
                        font.family: Theme.fontFamily
                        width: rowCol.width
                        text: modelData.value
                        color: Theme.textPrimary
                        font.pixelSize: Theme.fontSmall
                        wrapMode: Text.WordWrap
                    }
                }
            }
        }
    }

    // ---- before / after diff ----
    Row {
        id: diffRow
        anchors.top: title.bottom
        anchors.topMargin: 8
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: noteText.top
        anchors.margins: 12
        spacing: 12
        visible: root.hasDiff && root.payload.busy !== true

        Repeater {
            model: [
                { head: "Before", body: root.payload.before || "" },
                { head: "After",  body: root.payload.after  || "" }
            ]
            delegate: Rectangle {
                required property var modelData
                width: (diffRow.width - 12) / 2
                height: diffRow.height
                radius: 8
                color: "#0b1219"
                border.color: Theme.surfaceAlt
                border.width: 1

                Text {
                    font.family: Theme.fontFamily
                    id: diffHead
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: 8
                    text: modelData.head
                    color: Theme.accent
                    font.pixelSize: Theme.fontSmall - 1
                    font.bold: true
                }
                // Scrolls: the preprocessing diff can list up to 10 examples,
                // which overflow a fixed pane.
                Flickable {
                    anchors.top: diffHead.bottom
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 8
                    anchors.topMargin: 4
                    clip: true
                    contentHeight: diffBody.height
                    boundsBehavior: Flickable.StopAtBounds
                    Text {
                        font.family: Theme.fontFamily
                        id: diffBody
                        width: parent.width
                        text: modelData.body
                        color: Theme.textSecondary
                        font.pixelSize: Theme.fontSmall
                        wrapMode: Text.WordWrap
                    }
                }
            }
        }
    }

    Text {
        font.family: Theme.fontFamily
        id: noteText
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 12
        wrapMode: Text.WordWrap
        text: root.payload.note || ""
        visible: text.length > 0
        color: Theme.textMuted
        font.pixelSize: Theme.fontSmall - 1
    }
}
