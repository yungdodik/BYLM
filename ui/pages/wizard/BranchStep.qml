import QtQuick
import QtQuick.Controls.Basic
import ui

// Step 2 — the early branch. Sets newProjectVM.modeInput to 'scratch' or
// 'finetune'; on Next the VM writes build_mode and reshapes the step list.
Item {
    id: step

    Column {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.right: parent.right
        spacing: 16

        Text {
            font.family: Theme.fontFamily
            text: "How do you want to build this model?"
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        Row {
            spacing: 20

            Repeater {
                model: [
                    { key: "finetune", title: "Fine-tune existing model",
                      blurb: "Start from a pretrained model (e.g. GPT-2) and adapt it to your data. Fewer steps, faster." },
                    { key: "scratch",  title: "Build from scratch",
                      blurb: "Train a new model end-to-end: your own tokenizer and architecture. Full control." }
                ]
                delegate: Rectangle {
                    id: card
                    required property var modelData
                    width: 300; height: 170
                    radius: Theme.radiusLarge
                    property bool selected: newProjectVM.modeInput === modelData.key
                    color: selected ? Theme.surfaceAlt : Theme.surface
                    border.width: selected ? 2 : 1
                    border.color: selected ? Theme.accent : Theme.textMuted
                    Behavior on border.color { ColorAnimation { duration: Theme.animDuration } }

                    Column {
                        anchors.fill: parent
                        anchors.margins: 18
                        spacing: 10
                        Text {
                            font.family: Theme.fontFamily
                            text: card.modelData.title
                            color: card.selected ? Theme.accent : Theme.textPrimary
                            font.pixelSize: Theme.fontBody + 2
                            font.bold: true
                            width: parent.width
                            wrapMode: Text.WordWrap
                        }
                        Text {
                            font.family: Theme.fontFamily
                            text: card.modelData.blurb
                            color: Theme.textSecondary
                            font.pixelSize: Theme.fontSmall
                            width: parent.width
                            wrapMode: Text.WordWrap
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: newProjectVM.modeInput = card.modelData.key
                    }
                }
            }
        }
    }
}
