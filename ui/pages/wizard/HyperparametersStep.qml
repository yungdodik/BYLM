import QtQuick
import QtQuick.Controls.Basic
import ui
import "../../components"

// Final step — training hyperparameters. Seeds from the VM's defaults, then
// writes the full map back into newProjectVM.hyperparams. On Finish the VM
// validates + saves them and emits finished(projectPath) -> Dashboard.
//
// Basic knobs are always visible; the rest (scheduler, warmup, weight decay,
// grad accumulation, max-grad-norm, quantization, seed, validation, early stop)
// live under an "Advanced" toggle so the common case stays simple.
Item {
    id: step

    // Full param map (defaults + user edits), kept complete so validation and
    // config.json carry every advanced field the trainer/defs.py now read.
    property var params: newProjectVM.defaultHyperparameters()
    property bool advancedOpen: false

    property var optimizers: ["adamw", "adam", "sgd", "adagrad"]
    property var schedulers: newProjectVM.schedulerOptions()
    // The comma keeps a binding dependency on `capabilities`, which arrives from
    // a background hardware probe a moment after this step opens — without it
    // the 4-bit/8-bit options would stay hidden on a machine that supports them.
    property var quants: (newProjectVM.capabilities, newProjectVM.quantizationOptions())
    property var precisions: newProjectVM.precisionOptions()
    // Only the scratch branch trains a real model in-process — precision is a
    // choice about ITS training run. Fine-tune keeps quantization instead so
    // a non-programmer never sees two dropdowns that both read as "precision".
    property bool isScratch: newProjectVM.mode === "scratch"

    function push(key, value) {
        var p = params
        p[key] = value
        params = p
        newProjectVM.hyperparams = p
        newProjectVM.refreshPreview()      // estimates track every edit
    }

    function idxOf(list, key) {
        for (var i = 0; i < list.length; i++)
            if (list[i].key === key) return i
        return 0
    }

    Component.onCompleted: {
        newProjectVM.hyperparams = params
        newProjectVM.refreshPreview()
    }

    // Small themed checkbox (Basic style's default is invisible on dark bg).
    component AdvCheck: CheckBox {
        id: cb
        property string paramKey: ""
        onToggled: step.push(paramKey, checked)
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

    // Reusable dark-styled text field for the numeric doubles.
    component NumField: TextField {
        font.family: Theme.fontFamily
        color: Theme.textPrimary
        width: 220
        background: Rectangle { radius: 8; color: Theme.surface
                                border.color: Theme.textMuted; border.width: 1 }
    }

    Flickable {
        id: flick
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 12
        contentHeight: form.height
        clip: true
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

        Column {
            id: form
            width: flick.width
            spacing: 16

            Text {
                font.family: Theme.fontFamily
                text: "Set the training hyperparameters (defaults are a good start)."
                color: Theme.textSecondary
                font.pixelSize: Theme.fontBody
            }

            // ---- basic ---------------------------------------------------
            Grid {
                columns: 3
                columnSpacing: 12
                rowSpacing: 14
                verticalItemAlignment: Grid.AlignVCenter

                Text { font.family: Theme.fontFamily; text: "Optimizer"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "The rule used to adjust the model after each batch. AdamW is "
                          + "the safe default for language models; SGD is simpler but "
                          + "usually needs more tuning."
                }
                AppComboBox {
                    font.family: Theme.fontFamily
                    width: 220
                    model: step.optimizers
                    currentIndex: Math.max(0, step.optimizers.indexOf(step.params.optimizer))
                    onActivated: step.push("optimizer", step.optimizers[currentIndex])
                }

                Text { font.family: Theme.fontFamily; text: "Learning rate"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "How big a step the model takes each time it corrects itself. "
                          + "Too high and training becomes unstable; too low and it "
                          + "barely improves. The default of 0.0001 is a common start."
                }
                NumField {
                    text: "" + step.params.learning_rate
                    onEditingFinished: step.push("learning_rate", parseFloat(text))
                }

                Text { font.family: Theme.fontFamily; text: "Batch size"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "How many text samples the model looks at before each "
                          + "correction. Bigger batches train more smoothly but use more "
                          + "memory — the first thing to lower if you run out of GPU memory."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    from: 4; to: 1024; stepSize: 4
                    value: step.params.batch_size
                    editable: true
                    onValueModified: step.push("batch_size", value)
                }

                Text { font.family: Theme.fontFamily; text: "Epochs"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "How many times the model reads through the whole dataset. "
                          + "More epochs means more learning, up to a point — after that "
                          + "it starts memorising instead of generalising."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    from: 1; to: 1000
                    value: step.params.num_epochs
                    editable: true
                    onValueModified: step.push("num_epochs", value)
                }
            }

            // ---- advanced toggle ----------------------------------------
            Button {
                id: advToggle
                text: (step.advancedOpen ? "▾  " : "▸  ") + "Advanced settings"
                onClicked: step.advancedOpen = !step.advancedOpen
                background: Rectangle { color: "transparent" }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: advToggle.text; color: Theme.accent
                    font.pixelSize: Theme.fontBody; font.bold: true
                }
            }

            // ---- advanced ------------------------------------------------
            Grid {
                visible: step.advancedOpen
                columns: 3
                columnSpacing: 12
                rowSpacing: 14
                verticalItemAlignment: Grid.AlignVCenter

                Text { font.family: Theme.fontFamily; text: "LR scheduler"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "How the learning rate changes over training. 'Constant' "
                          + "keeps it fixed; 'linear'/'cosine' ease it down toward the "
                          + "end (usually with a short warm-up) for a steadier finish."
                }
                AppComboBox {
                    font.family: Theme.fontFamily
                    width: 220
                    model: step.schedulers
                    textRole: "name"
                    currentIndex: step.idxOf(step.schedulers, step.params.scheduler)
                    onActivated: step.push("scheduler", step.schedulers[currentIndex].key)
                }

                Text { font.family: Theme.fontFamily; text: "Warm-up steps"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "Ramp the learning rate up from zero over this many steps "
                          + "before the scheduler takes over. Steadies the first, "
                          + "wobbliest part of training. Ignored when the scheduler is "
                          + "'constant'."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    from: 0; to: 100000; stepSize: 100
                    value: step.params.warmup_steps || 0
                    editable: true
                    onValueModified: step.push("warmup_steps", value)
                }

                Text { font.family: Theme.fontFamily; text: "Weight decay"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "Gently pulls weights toward zero to curb over-fitting. "
                          + "0.01 is a common value; 0 turns it off."
                }
                NumField {
                    text: "" + (step.params.weight_decay !== undefined ? step.params.weight_decay : 0.01)
                    onEditingFinished: step.push("weight_decay", parseFloat(text))
                }

                Text { font.family: Theme.fontFamily; text: "Gradient accumulation"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "Sum the corrections from this many batches before updating "
                          + "— a way to act like a bigger batch without the memory cost. "
                          + "1 means update every batch."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    from: 1; to: 64
                    value: step.params.gradient_accumulation_steps || 1
                    editable: true
                    onValueModified: step.push("gradient_accumulation_steps", value)
                }

                Text { font.family: Theme.fontFamily; text: "Max gradient norm"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "Caps how large a single correction can be, which stops rare "
                          + "spikes from destabilising training. 1.0 is typical."
                }
                NumField {
                    text: "" + (step.params.max_grad_norm !== undefined ? step.params.max_grad_norm : 1.0)
                    onEditingFinished: step.push("max_grad_norm", parseFloat(text))
                }

                Text { font.family: Theme.fontFamily; text: "Quantization"; visible: !step.isScratch; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    visible: !step.isScratch
                    text: "Stores the ready-made model's weights in a smaller form so a "
                          + "bigger model fits in less graphics memory. The model you are "
                          + "training on top of it is unaffected — only the frozen weights "
                          + "underneath are compressed. 4-bit saves the most."
                          + (newProjectVM.capabilities.reason
                             ? ("\n\n" + newProjectVM.capabilities.reason) : "")
                }
                AppComboBox {
                    font.family: Theme.fontFamily
                    width: 220
                    visible: !step.isScratch
                    model: step.quants
                    textRole: "name"
                    currentIndex: step.idxOf(step.quants, step.params.quantization)
                    onActivated: step.push("quantization", step.quants[currentIndex].key)
                }

                Text { font.family: Theme.fontFamily; text: "Precision"; visible: step.isScratch; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    visible: step.isScratch
                    text: "How precisely the model's numbers are stored while training. "
                          + "'Automatic' picks the best option for your graphics card — "
                          + "16-bit options use about half the memory and can train faster, "
                          + "at a tiny cost in numeric precision."
                          + (newProjectVM.capabilities.reason ? ("\n\n" + newProjectVM.capabilities.reason) : "")
                }
                AppComboBox {
                    font.family: Theme.fontFamily
                    width: 220
                    visible: step.isScratch
                    model: step.precisions
                    textRole: "name"
                    currentIndex: step.idxOf(step.precisions, step.params.precision)
                    onActivated: step.push("precision", step.precisions[currentIndex].key)
                }

                Text {
                    font.family: Theme.fontFamily
                    text: "Context window"
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "hf"
                    color: Theme.textPrimary; font.pixelSize: Theme.fontBody
                }
                InfoButton {
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "hf"
                    text: "How much text the model can see at once — its short-term "
                          + "memory, counted in tokens. Longer context handles longer "
                          + "passages but costs sharply more memory. \"Fit to my data\" "
                          + "sets this to the smallest value that still fits your longest "
                          + "example without cutting it off."
                }
                Row {
                    spacing: 8
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "hf"
                    SpinBox {
                        font.family: Theme.fontFamily
                        from: 128; to: (newProjectVM.modelConfig || {}).max_context || 1024; stepSize: 128
                        value: newProjectVM.hpContext
                        editable: true
                        onValueModified: { newProjectVM.hpContext = value
                                           newProjectVM.refreshPreview() }
                    }
                    Button {
                        id: fitHpBtn
                        text: "Fit to my data"
                        onClicked: {
                            newProjectVM.applyAutoHpContext()
                            newProjectVM.refreshPreview()
                        }
                        background: Rectangle {
                            radius: Theme.radius
                            color: fitHpBtn.hovered ? Theme.surfaceAlt : Theme.surface
                            border.color: Theme.textMuted; border.width: 1
                        }
                        contentItem: Text {
                            font.family: Theme.fontFamily
                            text: fitHpBtn.text; color: Theme.textPrimary
                            padding: 8
                            horizontalAlignment: Text.AlignHCenter
                        }
                    }
                }

                // Continuing your own model: the window is whatever that model
                // was built with and cannot be changed. Three cells, like every
                // other row — a single item here would shift the whole rest of
                // the grid one column left.
                Text {
                    font.family: Theme.fontFamily
                    text: "Context window"
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "checkpoint"
                    color: Theme.textPrimary; font.pixelSize: Theme.fontBody
                }
                InfoButton {
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "checkpoint"
                    text: "How much text the model reads at once. This one is fixed "
                          + "— you're continuing a model you already trained, and it "
                          + "was built to read exactly this much."
                }
                Text {
                    font.family: Theme.fontFamily
                    text: ((newProjectVM.modelConfig || {}).context_window || 0)
                          + " tokens (fixed)"
                    visible: !step.isScratch && (newProjectVM.modelConfig || {}).base_source === "checkpoint"
                    color: Theme.textSecondary; font.pixelSize: Theme.fontBody
                }

                Text { font.family: Theme.fontFamily; text: "Random seed"; color: Theme.textPrimary; font.pixelSize: Theme.fontBody }
                InfoButton {
                    text: "Fixes the randomness so the same setup reproduces the same "
                          + "run. Change it to get a different random start."
                }
                SpinBox {
                    font.family: Theme.fontFamily
                    from: 0; to: 2000000000
                    value: step.params.seed || 42
                    editable: true
                    onValueModified: step.push("seed", value)
                }
            }

            Column {
                visible: step.advancedOpen
                spacing: 10
                AdvCheck {
                    text: "Validate on a held-out slice of the data"
                    paramKey: "use_validation"
                    checked: step.params.use_validation !== false
                }
                AdvCheck {
                    text: "Stop early if validation stops improving"
                    paramKey: "early_stopping"
                    checked: step.params.early_stopping === true
                }
                Row {
                    spacing: 6
                    AdvCheck {
                        text: "Use less graphics memory (slower training)"
                        paramKey: "gradient_checkpointing"
                        checked: step.params.gradient_checkpointing === true
                    }
                    InfoButton {
                        text: "Normally training keeps every layer's intermediate work in "
                              + "graphics memory so it's ready when needed. This throws most "
                              + "of it away and recomputes it on the fly instead — training "
                              + "takes about 30% longer, but uses much less graphics memory. "
                              + "Turn this on if you get an out-of-memory error."
                    }
                }
            }

            Text {
                font.family: Theme.fontFamily
                text: "Press Finish to save and open the project dashboard."
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall
            }
        }
    }

    PreviewPane {
        id: preview
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 4
        height: 150
        payload: newProjectVM.preview
    }
}
