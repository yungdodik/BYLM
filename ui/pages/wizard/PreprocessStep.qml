import QtQuick
import QtQuick.Controls.Basic
import ui
import "../../components"

// Step 4 — preprocessing options. Two presets ("Clean it up" / "Leave it
// alone") plus a collapsed Advanced list of the nine operations
// (newProjectVM.preprocessOptions(), spec §6) + the remove_matches regex
// field. Render order follows preprocessOptions()'s own order — that IS
// pipeline order (spec §6.1) — never re-sorted here.
//
// Touching any Advanced box (or the regex field) flips the header to
// "Custom" through one derived rule, no special case for remove_matches
// (spec §6.5): the preset is whatever set of ticked names happens to match,
// never a separately stored mode.
//
// The PreviewPane shows the before/after diff on a real sample — the preview
// the old PreprocessingDialog had — refreshed as options are toggled.
Item {
    id: step

    property var optionRows: []          // newProjectVM.preprocessOptions(), cached
    property var methodStates: ({})      // name -> bool
    property string preset: "clean"      // "clean" | "none" | "custom"
    property bool advancedOpen: false
    property string regexError: ""

    // Plain-language "what it does to your text" sentences for each option's
    // InfoButton — never the method name (spec §6.5).
    readonly property var infoText: ({
        remove_matches: "Deletes any bit of text that matches the pattern you "
            + "type below — handy for stripping timestamps, page numbers or "
            + "other junk that repeats throughout your files.",
        strip_html: "Removes HTML tags (like <b>) and web codes (like &amp;) "
            + "so only the readable words are left.",
        strip_control_chars: "Removes invisible characters that sometimes end "
            + "up in text files, without touching normal line breaks or tabs.",
        normalize_unicode: "Makes accented letters and symbols consistent, so "
            + "the same character written two different ways is treated as one.",
        tidy_whitespace: "Cleans up extra spaces and blank lines, but keeps "
            + "your paragraphs exactly where they are.",
        remove_urls: "Removes web addresses (things starting with http:// or "
            + "https://) from your text.",
        lowercase: "Turns every letter lowercase. If your dataset is shaped "
            + "as questions and answers, this turns that formatting off — "
            + "you'll see a warning if it applies here.",
        remove_duplicates: "Removes rows that are exact repeats of another "
            + "row, so the model doesn't see the same text twice.",
    })

    function optionsList() { return step.optionRows }

    function statesToList() {
        var chosen = []
        for (var i = 0; i < step.optionRows.length; i++) {
            var name = step.optionRows[i].name
            if (step.methodStates[name]) chosen.push(name)
        }
        return chosen
    }

    function pushMethods() {
        newProjectVM.preprocessMethods = step.statesToList()
        newProjectVM.refreshPreview()
    }

    function derivePreset() {
        var chosen = {}
        var i
        for (i = 0; i < step.optionRows.length; i++)
            if (step.methodStates[step.optionRows[i].name]) chosen[step.optionRows[i].name] = true
        var clean = {}
        for (i = 0; i < step.optionRows.length; i++)
            if (step.optionRows[i].default === true) clean[step.optionRows[i].name] = true
        var chosenKeys = Object.keys(chosen)
        if (chosenKeys.length === 0) return "none"
        var cleanKeys = Object.keys(clean)
        if (chosenKeys.length === cleanKeys.length) {
            var same = true
            for (i = 0; i < chosenKeys.length; i++)
                if (!clean[chosenKeys[i]]) { same = false; break }
            if (same) return "clean"
        }
        return "custom"
    }

    function applyPreset(name) {
        var states = {}
        for (var i = 0; i < step.optionRows.length; i++) {
            var o = step.optionRows[i]
            states[o.name] = name === "clean" ? (o.default === true) : false
        }
        step.methodStates = states
        step.preset = name
        step.pushMethods()
    }

    function toggleMethod(name, checked) {
        var states = step.methodStates
        states[name] = checked
        step.methodStates = states
        step.preset = step.derivePreset()
        step.pushMethods()
    }

    Component.onCompleted: {
        step.optionRows = newProjectVM.preprocessOptions()
        var existing = newProjectVM.preprocessMethods
        if (newProjectVM.preprocessChosen) {
            var states = {}
            for (var i = 0; i < existing.length; i++) states[existing[i]] = true
            step.methodStates = states
            step.preset = step.derivePreset()
        } else {
            step.applyPreset("clean")
        }
        step.regexError = newProjectVM.validateRegex(newProjectVM.preprocessRegex)
        newProjectVM.refreshPreview()
    }

    Text {
        font.family: Theme.fontFamily
        id: hint
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        wrapMode: Text.WordWrap
        text: "Clean the text before training. A sensible preset is picked for you."
        color: Theme.textSecondary
        font.pixelSize: Theme.fontBody
    }

    // ---- the two presets ------------------------------------------------
    Row {
        id: presetRow
        anchors.top: hint.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        spacing: 10

        component PresetBtn: Button {
            id: pbtn
            required property string presetKey
            height: 42
            width: Math.max(220, implicitContentWidth + 28)
            background: Rectangle {
                radius: Theme.radius
                color: step.preset === pbtn.presetKey ? Theme.accent : Theme.surface
                border.color: Theme.textMuted; border.width: 1
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: pbtn.text
                padding: 10
                color: step.preset === pbtn.presetKey ? Theme.onAccent : Theme.textPrimary
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
            onClicked: step.applyPreset(pbtn.presetKey)
        }

        PresetBtn { presetKey: "clean"; text: "Clean it up (recommended)" }
        PresetBtn { presetKey: "none"; text: "Leave my text exactly as it is" }

        Text {
            anchors.verticalCenter: parent.verticalCenter
            font.family: Theme.fontFamily
            text: step.preset === "custom" ? "Custom" : ""
            color: Theme.accent
            font.bold: true
            font.pixelSize: Theme.fontBody
        }
    }

    // ---- Advanced (collapsed) --------------------------------------------
    Text {
        id: advancedToggle
        anchors.top: presetRow.bottom
        anchors.topMargin: 14
        anchors.left: parent.left
        font.family: Theme.fontFamily
        text: (step.advancedOpen ? "▾  " : "▸  ") + "Advanced"
        color: Theme.accent
        font.pixelSize: Theme.fontSmall
        font.bold: true
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: step.advancedOpen = !step.advancedOpen
        }
    }

    // One screen, no scrolling (spec §6.5) — the eight rows plus the regex
    // field render in declaration order, which IS pipeline order.
    Column {
        id: advancedCol
        visible: step.advancedOpen
        anchors.top: advancedToggle.bottom
        anchors.topMargin: 8
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 12
        spacing: 6
        clip: true

        Repeater {
            id: optRepeater
            objectName: "optRepeater"
            model: step.optionRows
            delegate: Column {
                id: optRow
                required property var modelData
                width: advancedCol.width
                spacing: 4

                Row {
                    spacing: 8
                    AppCheckBox {
                        id: box
                        text: optRow.modelData.label
                        // Set once from the model (unchanged per delegate,
                        // never re-bound to a later external value) — the
                        // toggle handler below reads box.checked directly,
                        // never through a delayed alias, so this can't
                        // reproduce the one-click-late bug a `property alias
                        // checked: box.checked` used to cause here.
                        checked: step.methodStates[optRow.modelData.name] === true
                        onCheckedChanged: step.toggleMethod(optRow.modelData.name, checked)
                    }
                    InfoButton {
                        anchors.verticalCenter: parent.verticalCenter
                        text: step.infoText[optRow.modelData.name] || optRow.modelData.label
                    }
                }

                // The regex field lives right under remove_matches (spec
                // §6.4 — position 0, so the field sits with its checkbox).
                Row {
                    visible: optRow.modelData.name === "remove_matches"
                    leftPadding: 30
                    spacing: 8

                    Column {
                        spacing: 2
                        TextField {
                            id: regexField
                            font.family: Theme.fontFamily
                            width: 320
                            height: 36
                            text: newProjectVM.preprocessRegex
                            placeholderText: "e.g. \\[.*?\\]"
                            color: Theme.textPrimary
                            placeholderTextColor: Theme.textMuted
                            font.pixelSize: Theme.fontSmall
                            selectByMouse: true
                            onTextChanged: {
                                newProjectVM.preprocessRegex = text
                                step.regexError = newProjectVM.validateRegex(text)
                                newProjectVM.refreshPreview()
                            }
                            background: Rectangle {
                                radius: Theme.radius
                                color: Theme.surface
                                border.width: 1
                                border.color: step.regexError !== "" ? "#e06c6c"
                                              : (regexField.activeFocus ? Theme.accent : Theme.textMuted)
                            }
                        }
                        Text {
                            font.family: Theme.fontFamily
                            visible: step.regexError !== ""
                            width: 320
                            wrapMode: Text.WordWrap
                            text: "⚠ " + step.regexError
                            color: "#e06c6c"
                            font.pixelSize: Theme.fontSmall - 1
                        }
                    }

                    InfoButton {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Examples: \\[.*?\\] removes a bracketed timestamp "
                            + "like [12:04]. ^\\d+$ removes a line that is just a "
                            + "number. <[^>]+> removes a tag. Page \\d+ removes "
                            + "text like \"Page 12\". ^>.*$ removes a quoted line. "
                            + "^ means the start of a line and $ means the end of "
                            + "a line, not the whole text."
                    }

                    // The app's first external link (spec §6.4) — deliberate:
                    // nothing else in BYLM leaves the machine.
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        font.family: Theme.fontFamily
                        text: "Regex help ↗"
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall - 1
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: Qt.openUrlExternally("https://regex101.com")
                        }
                    }
                }
            }
        }
    }

    PreviewPane {
        id: preview
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 4
        height: step.advancedOpen ? 150 : 220
        payload: newProjectVM.preview
    }
}
