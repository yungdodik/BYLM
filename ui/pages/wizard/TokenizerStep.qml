import QtQuick
import QtQuick.Controls.Basic
import ui
import "../../components"

// Tokenizer step. Two modes:
//   * pre-trained — download a ready-made tokenizer (GPT-2, BERT, …). Default,
//     since it "just works" and needs no training step.
//   * custom      — train a fresh tokenizer on the preprocessed dataset.
// The PreviewPane describes the choice; on a resumed project (a tokenizer
// already on disk) it shows a real tokenisation.
Item {
    id: step

    property var types: newProjectVM.tokenizerTypes()
    property var pretrained: newProjectVM.pretrainedTokenizers()

    Column {
        id: form
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.right: parent.right
        spacing: 16

        Text {
            font.family: Theme.fontFamily
            text: "Choose how your model turns text into tokens."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        // ---- mode toggle -------------------------------------------------
        Row {
            spacing: 10
            Repeater {
                model: [
                    { key: "pretrained", label: "Use a pre-trained tokenizer" },
                    { key: "custom",     label: "Train my own" }
                ]
                delegate: Button {
                    id: modeBtn
                    required property var modelData
                    text: modelData.label
                    height: 42
                    width: Math.max(200, implicitContentWidth + 28)
                    onClicked: {
                        newProjectVM.tokenizerMode = modelData.key
                        newProjectVM.refreshPreview()
                    }
                    background: Rectangle {
                        radius: Theme.radius
                        color: newProjectVM.tokenizerMode === modeBtn.modelData.key
                               ? Theme.accent : Theme.surface
                        border.color: Theme.textMuted; border.width: 1
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: modeBtn.text
                        padding: 10
                        color: newProjectVM.tokenizerMode === modeBtn.modelData.key
                               ? Theme.background : Theme.textPrimary
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
            InfoButton {
                anchors.verticalCenter: parent.verticalCenter
                text: "A pre-trained tokenizer (e.g. GPT-2's) is ready instantly "
                      + "and a solid default. Training your own tailors the "
                      + "vocabulary to your dataset — useful for unusual text, but "
                      + "an extra step."
            }
        }

        // ---- pre-trained picker -----------------------------------------
        Row {
            visible: newProjectVM.tokenizerMode === "pretrained"
            spacing: 10
            Text {
                font.family: Theme.fontFamily
                text: "Tokenizer:"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
                anchors.verticalCenter: parent.verticalCenter
            }
            AppComboBox {
                font.family: Theme.fontFamily
                id: preCombo
                width: 340
                model: step.pretrained
                textRole: "name"
                onActivated: {
                    if (step.pretrained.length > 0) {
                        newProjectVM.baseTokenizerInput = step.pretrained[currentIndex].key
                        newProjectVM.refreshPreview()
                    }
                }
                Component.onCompleted: {
                    if (step.pretrained.length > 0 && newProjectVM.baseTokenizerInput === "") {
                        newProjectVM.baseTokenizerInput = step.pretrained[0].key
                        newProjectVM.refreshPreview()
                    }
                }
            }
        }

        // ---- custom controls --------------------------------------------
        Column {
            visible: newProjectVM.tokenizerMode === "custom"
            spacing: 16

            Row {
                spacing: 10
                Text {
                    font.family: Theme.fontFamily
                    text: "Type:"; color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                    anchors.verticalCenter: parent.verticalCenter
                }
                InfoButton {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "A tokenizer chops text into the pieces the model reads. "
                          + "BPE is the usual choice for GPT-style models; the "
                          + "others split words slightly differently."
                }
                AppComboBox {
                    font.family: Theme.fontFamily
                    id: typeCombo
                    width: 320
                    model: step.types
                    textRole: "name"
                    onActivated: {
                        if (step.types.length > 0) {
                            var t = step.types[currentIndex]
                            newProjectVM.tokenizerType = t.key
                            newProjectVM.vocabSize = t.recommended_vocab
                            newProjectVM.refreshPreview()
                        }
                    }
                    Component.onCompleted: {
                        if (step.types.length > 0) {
                            newProjectVM.tokenizerType = step.types[0].key
                            newProjectVM.vocabSize = step.types[0].recommended_vocab
                        }
                    }
                }
            }

            Row {
                spacing: 10
                Text {
                    font.family: Theme.fontFamily
                    text: "Vocabulary size:"; color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                    anchors.verticalCenter: parent.verticalCenter
                }
                InfoButton {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "How many distinct pieces the tokenizer may learn. Larger "
                          + "vocabularies mean shorter sequences (faster reading) "
                          + "but a bigger model. 30,000 is a common choice for English."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    id: vocabSpin
                    from: 1000; to: 200000; stepSize: 1000
                    value: newProjectVM.vocabSize
                    editable: true
                    onValueModified: {
                        newProjectVM.vocabSize = value
                        newProjectVM.refreshPreview()
                    }
                }
            }
        }
    }
}
