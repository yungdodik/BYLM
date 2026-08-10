import QtQuick
import QtQuick.Controls.Basic
import ui
import "../components"

// Dashboard — single adaptive screen: specs strip (top), loss graph (middle),
// logs (bottom). Buttons swap by TrainingVM.state:
//   idle     -> Start training
//   training -> Stop (with a fold-open "stop after N epochs" schedule)
//   done     -> Export · Run inference · Retrain
//   error    -> Retry (Start)
// Training is launched ONLY here, by deliberate press.
Item {
    id: page

    // Set when opened via appController.openProject(path) (wizard Finish / launch).
    property string projectPath: ""

    // Push the project into the shared TrainingVM (builds specs, picks state).
    onProjectPathChanged: if (projectPath.length > 0) trainingVM.projectPath = projectPath
    Component.onCompleted: if (projectPath.length > 0) trainingVM.projectPath = projectPath

    // VM asks to open Inference — carry this project across so it arrives
    // already selected instead of making the user pick it again.
    Connections {
        target: trainingVM
        function onInferenceRequested() {
            page.StackView.view.push("Inference.qml",
                                     { "projectPath": page.projectPath })
        }
    }

    NavHeader {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Dashboard"
        showHome: true
        onHomeClicked: page.StackView.view.pop(null)
    }

    // ---------------- Specs strip (top) ----------------
    Rectangle {
        id: specsStrip
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 24
        height: 92
        radius: Theme.radius
        color: Theme.surface
        border.color: Theme.surfaceAlt
        border.width: 1

        Row {
            anchors.fill: parent
            anchors.margins: 18
            spacing: 28

            // Project name + status
            Column {
                spacing: 4
                width: 220
                Text {
                    font.family: Theme.fontFamily
                    text: trainingVM.specs.name || page.projectPath
                    color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody + 2
                    font.bold: true
                    elide: Text.ElideRight
                    width: parent.width
                }
                Row {
                    spacing: 6
                    Rectangle {
                        width: 9; height: 9; radius: 4.5
                        anchors.verticalCenter: parent.verticalCenter
                        color: trainingVM.state === "training" ? Theme.accent
                             : trainingVM.state === "done" ? "#4CAF50"
                             : trainingVM.state === "error" ? "#E06C75"
                             : Theme.textMuted
                    }
                    Text {
                        font.family: Theme.fontFamily
                        text: trainingVM.state
                        color: Theme.textSecondary
                        font.pixelSize: Theme.fontSmall
                    }
                }
            }

            // Spec fields
            Repeater {
                model: [
                    { k: "Model",     v: trainingVM.specs.model || "—" },
                    { k: "Params",    v: trainingVM.specs.params || "—" },
                    { k: "Dataset",   v: trainingVM.specs.dataset || "—" },
                    { k: "Optimizer", v: trainingVM.specs.optimizer || "—" },
                    { k: "Epochs",    v: trainingVM.specs.epochs || "—" }
                ]
                delegate: Column {
                    required property var modelData
                    spacing: 4
                    anchors.verticalCenter: parent.verticalCenter
                    Text {
                        font.family: Theme.fontFamily
                        text: modelData.k
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall - 1
                    }
                    Text {
                        font.family: Theme.fontFamily
                        text: modelData.v
                        color: Theme.textPrimary
                        font.pixelSize: Theme.fontBody
                        font.bold: true
                    }
                }
            }
        }
    }

    // ---------------- Loss graph (middle) ----------------
    LossCanvas {
        id: graph
        anchors.top: specsStrip.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 24
        height: 280
        train: trainingVM.trainPoints
        val: trainingVM.valPoints
        perplexity: trainingVM.perplexity
    }

    // Live scalar readouts under the graph.
    Row {
        id: readouts
        anchors.top: graph.bottom
        anchors.left: parent.left
        anchors.margins: 24
        anchors.topMargin: 8
        spacing: 24
        // Also shown for stopped/paused: the last-seen numbers stay useful
        // after an interrupted run.
        visible: trainingVM.state === "training" || trainingVM.hasCheckpoint

        // Each metric occupies a FIXED-WIDTH slot with a monospaced value.
        // Without this the row reflowed on every loss update: "3.1234" -> "3.123"
        // is one char narrower, so every readout after it slid left. Fixed slots
        // + a fixed-width digit font keep the bar still.
        Repeater {
            model: [
                { k: "Loss",  v: trainingVM.loss.toFixed(4), w: 116 },
                { k: "Val",   v: trainingVM.valLoss > 0 ? trainingVM.valLoss.toFixed(4) : "—", w: 108 },
                { k: "LR",    v: trainingVM.learningRate > 0 ? trainingVM.learningRate.toExponential(2) : "—", w: 118 },
                { k: "Speed", v: trainingVM.speed > 0 ? trainingVM.speed.toFixed(1) + "/s" : "—", w: 112 },
                { k: "GPU",   v: trainingVM.gpuMemory || "—", w: 150 },
                { k: "ETA",   v: trainingVM.eta || "—", w: 104 },
                { k: "Epoch", v: trainingVM.totalEpochs > 0 ? (trainingVM.epoch + "/" + trainingVM.totalEpochs) : "—", w: 92 }
            ]
            delegate: Item {
                required property var modelData
                width: modelData.w
                height: 20
                // Both vertically centered: the label (proportional font) and
                // value (monospace) have different metrics, so without a shared
                // vertical anchor they sat on different lines.
                Text {
                    font.family: Theme.fontFamily
                    id: label
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    text: modelData.k + ":"
                    color: Theme.textMuted
                    font.pixelSize: Theme.fontSmall
                }
                // Same font as the label (not monospace) so both share a
                // baseline and line up. Digit-width changes still don't reflow
                // the row because each slot is a FIXED width (modelData.w) and
                // the value only grows rightward within its own slot.
                Text {
                    font.family: Theme.fontFamily
                    anchors.left: label.right
                    anchors.leftMargin: 5
                    anchors.verticalCenter: parent.verticalCenter
                    text: modelData.v
                    color: Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                    font.bold: true
                }
            }
        }
    }

    // ---------------- Logs (bottom) ----------------
    Rectangle {
        anchors.top: readouts.visible ? readouts.bottom : graph.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: controls.top
        anchors.margins: 24
        radius: Theme.radius
        color: "#0b1219"
        border.color: Theme.surfaceAlt
        border.width: 1

        ScrollView {
            id: logScroll
            anchors.fill: parent
            anchors.margins: 12
            clip: true
            TextArea {
                id: logView
                readOnly: true
                wrapMode: TextArea.Wrap
                text: trainingVM.logs.length > 0 ? trainingVM.logs : "Training logs will appear here."
                color: Theme.textSecondary
                font.family: "Consolas, monospace"
                font.pixelSize: Theme.fontSmall
                background: null
                // Auto-scroll to the bottom as logs grow.
                onTextChanged: cursorPosition = length
            }
        }
    }

    // ---------------- State-dependent controls (bottom) ----------------
    Row {
        id: controls
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 24
        spacing: 12

        // Nothing trained yet -> let the user reopen the wizard to change the
        // dataset, tokenizer, architecture or hyperparameters. Hidden the moment
        // a run exists (a checkpoint or a non-idle state), since editing setup
        // after training would invalidate it.
        DashButton {
            visible: trainingVM.state === "idle" && !trainingVM.hasCheckpoint
            text: "Edit setup"
            onClicked: page.StackView.view.push("NewProject.qml",
                                                { "resumePath": page.projectPath })
        }

        // idle / error -> Start (Retry)
        DashButton {
            visible: trainingVM.state === "idle" || trainingVM.state === "error"
            text: trainingVM.state === "error" ? "Retry" : "Start training"
            primary: true
            // Retry repeats the launch that failed (a resume stays a resume);
            // Start is always a fresh run.
            onClicked: trainingVM.state === "error" ? trainingVM.retry()
                                                    : trainingVM.start()
        }

        // training -> Stop (Pause was removed; Stop's schedule menu covers
        // "let the current epoch finish" without a separate pause control).
        // Stop folds open a schedule: unlike a hard cut-off (a quick, resumable
        // interrupt) Stop lets the current epoch finish cleanly, or runs a few
        // more first, so it isn't just "cut off now and save".
        Item {
            visible: trainingVM.state === "training"
            width: stopBtn.width
            height: stopBtn.height

            DashButton {
                id: stopBtn
                text: "Stop  ▾"
                danger: true
                onClicked: stopMenu.opened ? stopMenu.close() : stopMenu.open()
            }

            Popup {
                id: stopMenu
                // Fold upward out of the button (controls sit at the screen
                // bottom, so a downward menu would be off-screen).
                y: -height - 8
                x: 0
                width: 220
                padding: 6
                modal: false
                background: Rectangle {
                    color: Theme.surface; radius: Theme.radius
                    border.color: Theme.surfaceAlt; border.width: 1
                }
                enter: Transition {
                    NumberAnimation { property: "opacity"; from: 0; to: 1
                                      duration: Theme.animDuration; easing.type: Easing.OutCubic }
                }

                contentItem: Column {
                    spacing: 2
                    Repeater {
                        model: [
                            { label: "Stop now",        n: 0 },
                            { label: "After this epoch", n: 1 },
                            { label: "After 2 epochs",   n: 2 },
                            { label: "After 5 epochs",   n: 5 }
                        ]
                        delegate: Button {
                            id: opt
                            required property var modelData
                            width: 208
                            height: 38
                            onClicked: { trainingVM.stopAfter(modelData.n); stopMenu.close() }
                            background: Rectangle {
                                radius: 8
                                color: opt.hovered ? Theme.surfaceAlt : "transparent"
                            }
                            contentItem: Text {
                                font.family: Theme.fontFamily
                                text: opt.modelData.label
                                color: opt.modelData.n === 0 ? "#e0574f" : Theme.textPrimary
                                font.pixelSize: Theme.fontBody
                                leftPadding: 10
                                verticalAlignment: Text.AlignVCenter
                            }
                        }
                    }
                }
            }
        }

        // stopped / paused -> the run was interrupted, so offer to continue it
        // from its last checkpoint rather than pretending it finished.
        DashButton {
            visible: trainingVM.state === "stopped" || trainingVM.state === "paused"
            text: "Resume"
            primary: true
            onClicked: trainingVM.retrain()
        }
        DashButton {
            visible: trainingVM.state === "stopped" || trainingVM.state === "paused"
            text: "Start over"
            onClicked: trainingVM.start()
        }

        // Any finished-or-interrupted run left a checkpoint, so these apply to
        // all three of done / stopped / paused.
        DashButton {
            visible: trainingVM.hasCheckpoint
            text: "Export"
            onClicked: { exportPopup.reload(); exportPopup.open() }
        }
        DashButton {
            visible: trainingVM.hasCheckpoint
            text: "Run inference"
            onClicked: trainingVM.runInference()
        }
        DashButton {
            visible: trainingVM.state === "done"
            text: "Retrain"
            primary: true
            onClicked: trainingVM.retrain()
        }

        // done -> "Train more": today's run finished, but that doesn't have to
        // be the end — pick a few more epochs and keep going from the last
        // checkpoint. Same fold-open menu pattern as the Stop schedule above.
        Item {
            visible: trainingVM.state === "done"
            width: trainMoreBtn.width
            height: trainMoreBtn.height

            DashButton {
                id: trainMoreBtn
                text: "Train more  ▾"
                onClicked: trainMoreMenu.opened ? trainMoreMenu.close() : trainMoreMenu.open()
            }

            Popup {
                id: trainMoreMenu
                y: -height - 8
                x: 0
                width: 220
                padding: 6
                modal: false
                background: Rectangle {
                    color: Theme.surface; radius: Theme.radius
                    border.color: Theme.surfaceAlt; border.width: 1
                }
                enter: Transition {
                    NumberAnimation { property: "opacity"; from: 0; to: 1
                                      duration: Theme.animDuration; easing.type: Easing.OutCubic }
                }

                contentItem: Column {
                    spacing: 2
                    Repeater {
                        model: [
                            { label: "+1 epoch",  n: 1 },
                            { label: "+2 epochs", n: 2 },
                            { label: "+5 epochs", n: 5 }
                        ]
                        delegate: Button {
                            id: opt
                            required property var modelData
                            width: 208
                            height: 38
                            onClicked: { trainingVM.trainMore(opt.modelData.n); trainMoreMenu.close() }
                            background: Rectangle {
                                radius: 8
                                color: opt.hovered ? Theme.surfaceAlt : "transparent"
                            }
                            contentItem: Text {
                                font.family: Theme.fontFamily
                                text: opt.modelData.label
                                color: Theme.textPrimary
                                font.pixelSize: Theme.fontBody
                                leftPadding: 10
                                verticalAlignment: Text.AlignVCenter
                            }
                        }
                    }
                }
            }
        }
    }

    // Small reusable themed button (kept local to the Dashboard).
    component DashButton: Button {
        id: btn
        property bool primary: false
        property bool danger: false
        width: Math.max(120, implicitContentWidth + 32)
        height: 44
        background: Rectangle {
            radius: Theme.radius
            color: btn.danger ? (btn.hovered ? "#e0574f" : "#c0453d")
                 : btn.primary ? (btn.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent)
                 : (btn.hovered ? Theme.surfaceAlt : Theme.surface)
            border.color: (btn.primary || btn.danger) ? "transparent" : Theme.textMuted
            border.width: 1
        }
        contentItem: Text {
            font.family: Theme.fontFamily
            text: btn.text
            color: btn.danger ? "#ffffff"
                 : btn.primary ? Theme.onAccent : Theme.textPrimary
            font.bold: btn.primary
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    // ---------------- Export popup (compact) ----------------
    Popup {
        id: exportPopup
        anchors.centerIn: Overlay.overlay
        width: 520
        height: 420
        modal: true
        padding: 20

        property var checkpoints: []
        property var formats: []
        property int selectedCkpt: -1
        property int selectedFmt: 0

        function reload() {
            checkpoints = trainingVM.exportCheckpoints();
            formats = trainingVM.exportFormats();
            selectedCkpt = checkpoints.length > 0 ? 0 : -1;
            selectedFmt = 0;
        }

        background: Rectangle {
            color: Theme.surface
            radius: Theme.radius
            border.color: Theme.surfaceAlt
            border.width: 1
        }

        contentItem: Column {
            spacing: 14

            Text {
                font.family: Theme.fontFamily
                text: "Export model"
                color: Theme.textPrimary
                font.pixelSize: Theme.fontBody + 2
                font.bold: true
            }

            Text { font.family: Theme.fontFamily; text: "Checkpoint"; color: Theme.textMuted; font.pixelSize: Theme.fontSmall }
            Rectangle {
                width: parent.width; height: 120
                radius: Theme.radius; color: "#0b1219"
                border.color: Theme.surfaceAlt; border.width: 1
                ListView {
                    id: ckptList
                    anchors.fill: parent
                    anchors.margins: 6
                    clip: true
                    model: exportPopup.checkpoints
                    delegate: Rectangle {
                        required property var modelData
                        required property int index
                        width: ckptList.width
                        height: 30
                        radius: 6
                        color: index === exportPopup.selectedCkpt ? Theme.surfaceAlt : "transparent"
                        Text {
                            font.family: Theme.fontFamily
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.left: parent.left; anchors.leftMargin: 8
                            text: (modelData.label || modelData.filename || "?")
                                  + "  ·  loss " + modelData.loss + "  ·  " + modelData.size_mb + " MB"
                            color: Theme.textSecondary
                            font.pixelSize: Theme.fontSmall
                        }
                        MouseArea {
                            anchors.fill: parent
                            onClicked: exportPopup.selectedCkpt = index
                        }
                    }
                    Text {
                        font.family: Theme.fontFamily
                        anchors.centerIn: parent
                        visible: ckptList.count === 0
                        text: "No checkpoints found."
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall
                    }
                }
            }

            Text { font.family: Theme.fontFamily; text: "Format"; color: Theme.textMuted; font.pixelSize: Theme.fontSmall }
            Row {
                spacing: 8
                Repeater {
                    model: exportPopup.formats
                    delegate: Button {
                        id: fmtBtn
                        required property var modelData
                        required property int index
                        text: modelData.key
                        height: 34
                        width: Math.max(90, implicitContentWidth + 20)
                        onClicked: exportPopup.selectedFmt = index
                        background: Rectangle {
                            radius: Theme.radius
                            color: index === exportPopup.selectedFmt ? Theme.accent : Theme.surfaceAlt
                        }
                        contentItem: Text {
                            font.family: Theme.fontFamily
                            text: fmtBtn.text
                            color: index === exportPopup.selectedFmt ? Theme.onAccent : Theme.textPrimary
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
            }

            Text {
                font.family: Theme.fontFamily
                width: parent.width
                text: trainingVM.exportBusy ? "Exporting…" : (trainingVM.exportLog || " ")
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall - 1
                wrapMode: Text.Wrap
                maximumLineCount: 2
                elide: Text.ElideRight
            }

            Row {
                spacing: 10
                DashButton {
                    text: "Export"
                    primary: true
                    enabled: exportPopup.selectedCkpt >= 0 && !trainingVM.exportBusy
                    onClicked: {
                        var ck = exportPopup.checkpoints[exportPopup.selectedCkpt];
                        var fm = exportPopup.formats[exportPopup.selectedFmt];
                        if (ck && fm) trainingVM.startExport(ck.path, fm.key);
                    }
                }
                DashButton {
                    text: "Close"
                    onClicked: exportPopup.close()
                }
            }
        }
    }
}
