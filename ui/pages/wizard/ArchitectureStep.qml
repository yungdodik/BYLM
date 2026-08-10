import QtQuick
import QtQuick.Controls.Basic
import ui
import "../../components"

// Step 6 (scratch) — design the model. Template buttons seed the four spinboxes;
// values bind to newProjectVM.arch* props. vocab_size is owned by the tokenizer
// (read at save time), so it is not shown here. On Next the VM validates, saves
// model_config, and regenerates defs.py.
//
// Every parameter carries an InfoButton, and the PreviewPane shows the live
// parameter-count / VRAM estimate the old ArchitectureDialog used to display.
Item {
    id: step

    property var templates: newProjectVM.architectureTemplates()

    Component.onCompleted: newProjectVM.refreshPreview()

    Column {
        id: form
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.right: parent.right
        spacing: 16

        Text {
            font.family: Theme.fontFamily
            text: "Pick a size preset, then fine-adjust if you like."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        Row {
            spacing: 12
            Repeater {
                model: step.templates
                delegate: Button {
                    id: tplBtn
                    required property var modelData
                    text: modelData.name
                    onClicked: {
                        newProjectVM.applyArchTemplate(modelData.key)
                        newProjectVM.refreshPreview()
                    }
                    background: Rectangle {
                        radius: Theme.radius
                        color: tplBtn.hovered ? Theme.surfaceAlt : Theme.surface
                        border.color: Theme.textMuted; border.width: 1
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: tplBtn.text; color: Theme.textPrimary
                        padding: 8
                        horizontalAlignment: Text.AlignHCenter
                    }
                }
            }
        }

        Grid {
            columns: 3
            columnSpacing: 12
            rowSpacing: 12
            verticalItemAlignment: Grid.AlignVCenter

            Text { font.family: Theme.fontFamily; text: "Layers"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
            InfoButton {
                text: "How many stacked blocks the model has — its depth. More "
                      + "layers can learn more complex patterns, but training gets "
                      + "slower and needs more memory."
            }
            SpinBox { font.family: Theme.fontFamily; from: 2; to: 48; value: newProjectVM.archLayers
                      editable: true
                      onValueModified: { newProjectVM.archLayers = value
                                         newProjectVM.refreshPreview() } }

            Text { font.family: Theme.fontFamily; text: "Hidden dim (d_model)"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
            InfoButton {
                text: "How much information the model carries about each word — its "
                      + "width. This grows the model size fastest of all these "
                      + "settings. It must divide evenly by the number of heads."
            }
            SpinBox { font.family: Theme.fontFamily; from: 256; to: 4096; stepSize: 256; value: newProjectVM.archDModel
                      editable: true
                      onValueModified: { newProjectVM.archDModel = value
                                         newProjectVM.refreshPreview() } }

            Text { font.family: Theme.fontFamily; text: "Attention heads"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
            InfoButton {
                text: "Attention is how the model looks back at earlier words. Heads "
                      + "split that into parallel viewpoints so it can track several "
                      + "relationships at once. 8–16 is typical."
            }
            SpinBox { font.family: Theme.fontFamily; from: 1; to: 64; value: newProjectVM.archHeads
                      editable: true
                      onValueModified: { newProjectVM.archHeads = value
                                         newProjectVM.refreshPreview() } }

            Text { font.family: Theme.fontFamily; text: "Context window"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
            InfoButton {
                text: "How much text the model can see at once — its short-term "
                      + "memory, counted in tokens. Longer context handles longer "
                      + "passages but costs sharply more memory. \"Fit to my data\" "
                      + "sets this to the smallest value that still fits your longest "
                      + "example without cutting it off."
            }
            Row {
                spacing: 8
                SpinBox { font.family: Theme.fontFamily; from: 128; to: 8192; stepSize: 128; value: newProjectVM.archContext
                          editable: true
                          onValueModified: { newProjectVM.archContext = value
                                             newProjectVM.refreshPreview() } }
                Button {
                    id: fitArchBtn
                    text: "Fit to my data"
                    onClicked: {
                        newProjectVM.applyAutoArchContext()
                        newProjectVM.refreshPreview()
                    }
                    background: Rectangle {
                        radius: Theme.radius
                        color: fitArchBtn.hovered ? Theme.surfaceAlt : Theme.surface
                        border.color: Theme.textMuted; border.width: 1
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: fitArchBtn.text; color: Theme.textPrimary
                        padding: 8
                        horizontalAlignment: Text.AlignHCenter
                    }
                }
            }
        }
    }

    PreviewPane {
        anchors.top: form.bottom
        anchors.topMargin: 16
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 4
        payload: newProjectVM.preview
    }
}
