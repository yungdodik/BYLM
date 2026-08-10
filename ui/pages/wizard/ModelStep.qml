import QtQuick
import QtQuick.Controls.Basic
import ui
import "../../components"

// Step 5 (fine-tune) — pick what to build the fine-tune on. Two sources:
//   * hf         — a ready-made GPT-2 (download its weights + tokenizer).
//   * checkpoint — one of the user's own finished projects (copy its
//                  tokenizer + architecture, continue from its checkpoint).
// Sets newProjectVM.baseSourceInput plus baseModelInput / baseCheckpointInput.
// On Next the VM fetches/copies what's needed (off-thread) and writes
// model_config to config.json. Selecting an entry shows its spec in the
// PreviewPane.
Item {
    id: step

    // Local search state. The HF list's model is assigned explicitly (see
    // performSearch below) because searchModels()/pretrainedModels() are plain
    // slot calls with no notify signal -- a `model: wizardModelSearch.searchModels(...)`
    // binding would only ever evaluate once.
    property string searchQuery: ""

    // How many pages the current results fill. Read back from the VM after
    // every change rather than bound, for the same no-notify-signal reason.
    property int pageCount: 1

    // Set when "Load more" is pressed: once the new batch lands, step forward
    // onto it rather than leaving the user on the page they were already on.
    property bool wantNextPage: false

    // Starts a search AND shows what we have meanwhile.
    function performSearch() {
        hfList.model = wizardModelSearch.searchModels(step.searchQuery, hideUnsupportedCheck.checked)
        step.pageCount = wizardModelSearch.modelPageCount(hideUnsupportedCheck.checked)
    }

    // Shows what we have, without starting anything. Used when a search lands —
    // calling performSearch() there would start the next search, whose finish
    // would start the next, forever.
    function applyRows() {
        hfList.model = wizardModelSearch.modelRows(hideUnsupportedCheck.checked)
        step.pageCount = wizardModelSearch.modelPageCount(hideUnsupportedCheck.checked)
    }

    // The search runs off the UI thread, so the results arrive after
    // performSearch() has already returned. This is what puts them on screen.
    Connections {
        target: wizardModelSearch
        function onModelSearchBusyChanged() {
            if (wizardModelSearch.modelSearchBusy)
                return
            if (step.wantNextPage) {
                step.wantNextPage = false
                wizardModelSearch.setModelPage(wizardModelSearch.modelPage + 1,
                                          hideUnsupportedCheck.checked)
            }
            step.applyRows()
        }
    }

    Component.onCompleted: {
        newProjectVM.refreshPreview()
        performSearch()
    }

    Text {
        font.family: Theme.fontFamily
        id: hint
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        wrapMode: Text.WordWrap
        text: "Choose what to build your fine-tune on."
        color: Theme.textSecondary
        font.pixelSize: Theme.fontBody
    }

    // ---- source toggle ----------------------------------------------------
    Row {
        id: sourceToggle
        anchors.top: hint.bottom
        anchors.topMargin: 10
        anchors.left: parent.left
        spacing: 10
        Repeater {
            model: [
                { key: "hf", label: "A ready-made model from the internet" },
                { key: "checkpoint", label: "One of my own trained models" }
            ]
            delegate: Button {
                id: sourceBtn
                required property var modelData
                text: modelData.label
                height: 42
                width: Math.max(220, implicitContentWidth + 28)
                onClicked: {
                    newProjectVM.baseSourceInput = modelData.key
                    newProjectVM.refreshPreview()
                }
                background: Rectangle {
                    radius: Theme.radius
                    color: newProjectVM.baseSourceInput === sourceBtn.modelData.key
                           ? Theme.accent : Theme.surface
                    border.color: Theme.textMuted; border.width: 1
                }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: sourceBtn.text
                    padding: 10
                    color: newProjectVM.baseSourceInput === sourceBtn.modelData.key
                           ? Theme.background : Theme.textPrimary
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
        InfoButton {
            anchors.verticalCenter: parent.verticalCenter
            text: "A ready-made model was already trained by someone else on a "
                  + "huge amount of text, then downloaded onto your machine — "
                  + "fine-tuning teaches it your material on top of that. "
                  + "Continuing one of your own models picks up training it "
                  + "already did, on new material."
        }
    }

    // ---- online model search ----------------------------------------------
    Row {
        id: searchRow
        visible: newProjectVM.baseSourceInput === "hf"
        anchors.top: sourceToggle.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        spacing: 12

        TextField {
            id: searchField
            font.family: Theme.fontFamily
            width: 360
            height: 46
            placeholderText: "Search for a model by name, e.g. \"gpt2\""
            color: Theme.textPrimary
            placeholderTextColor: Theme.textMuted
            font.pixelSize: Theme.fontBody
            selectByMouse: true
            onTextChanged: {
                step.searchQuery = text
                // Debounce: wait for a pause in typing before searching online,
                // instead of firing a request on every keystroke.
                searchDebounce.restart()
            }
            background: Rectangle {
                radius: Theme.radius
                color: Theme.surface
                border.width: 1
                border.color: searchField.activeFocus ? Theme.accent : Theme.textMuted
            }
        }

        AppCheckBox {
            id: hideUnsupportedCheck
            anchors.verticalCenter: searchField.verticalCenter
            text: "Hide models this app can't use"
            checked: true
            // Filtering is done on rows we already have — no new search needed.
            onCheckedChanged: step.applyRows()
        }
    }

    // Fires one search 350ms after the user stops typing.
    Timer {
        id: searchDebounce
        interval: 350
        repeat: false
        onTriggered: step.performSearch()
    }

    // ---- ready-made model picker -------------------------------------------
    ListView {
        id: hfList
        visible: newProjectVM.baseSourceInput === "hf"
        anchors.top: searchRow.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: pager.top
        anchors.bottomMargin: 8
        clip: true
        spacing: 8
        // Assigned explicitly by performSearch() -- see the comment on that
        // function for why this can't be a plain binding.
        model: []

        Text {
            anchors.centerIn: parent
            visible: !wizardModelSearch.modelSearchBusy && hfList.count === 0
            font.family: Theme.fontFamily
            width: parent.width - 24
            wrapMode: Text.WordWrap
            horizontalAlignment: Text.AlignHCenter
            text: step.searchQuery.length > 0
                  ? "No models matched that search. Try different words, or "
                    + "clear the box to see the recommended picks again."
                  : "No models to show yet."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        Text {
            anchors.centerIn: parent
            visible: wizardModelSearch.modelSearchBusy
            font.family: Theme.fontFamily
            text: "Searching the online model library…"
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        delegate: Rectangle {
            id: card
            required property var modelData
            width: ListView.view.width - 8
            height: 68
            radius: Theme.radius
            property bool selected: newProjectVM.baseModelInput === modelData.id
            property bool usable: modelData.supported !== false
            color: selected ? Theme.surfaceAlt : Theme.surface
            border.width: selected ? 2 : 1
            border.color: selected ? Theme.accent : Theme.textMuted
            opacity: usable ? 1.0 : 0.5

            Column {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 3
                Row {
                    spacing: 6
                    Text {
                        font.family: Theme.fontFamily
                        text: card.modelData.name
                        color: card.selected ? Theme.accent : Theme.textPrimary
                        font.pixelSize: Theme.fontBody; font.bold: true
                    }
                    Text {
                        font.family: Theme.fontFamily
                        visible: card.modelData.pinned === true
                        // Factual, not a promise: these ship with the app. It
                        // does not claim they have been fine-tuned end to end.
                        text: "· Built in"
                        color: Theme.accent
                        font.pixelSize: Theme.fontSmall
                    }
                }
                Text {
                    font.family: Theme.fontFamily
                    text: card.usable ? card.modelData.description : card.modelData.reason
                    color: Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                    wrapMode: Text.WordWrap
                    width: parent.width
                }
            }

            MouseArea {
                anchors.fill: parent
                enabled: card.usable
                cursorShape: card.usable ? Qt.PointingHandCursor : Qt.ArrowCursor
                onClicked: {
                    newProjectVM.baseModelInput = card.modelData.id
                    newProjectVM.selectModel(card.modelData.id)
                }
            }
        }
    }

    // ---- own-project picker -------------------------------------------------
    ListView {
        id: ownList
        visible: newProjectVM.baseSourceInput === "checkpoint"
        anchors.top: sourceToggle.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 12
        clip: true
        spacing: 8
        model: newProjectVM.baseSourceInput === "checkpoint" ? newProjectVM.ownModels() : []

        Text {
            anchors.centerIn: parent
            visible: ownList.count === 0
            font.family: Theme.fontFamily
            text: "None of your projects are finished enough to continue yet —\n"
                  + "they need a trained tokenizer, a saved architecture and at "
                  + "least one checkpoint."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
            horizontalAlignment: Text.AlignHCenter
        }

        delegate: Rectangle {
            required property var modelData
            width: ListView.view.width - 8
            height: 60
            radius: Theme.radius
            property bool selected: newProjectVM.baseCheckpointInput === modelData.path
            color: selected ? Theme.surfaceAlt : Theme.surface
            border.width: selected ? 2 : 1
            border.color: selected ? Theme.accent : Theme.textMuted

            Column {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 3
                Text {
                    font.family: Theme.fontFamily
                    text: modelData.name
                    color: parent.parent.selected ? Theme.accent : Theme.textPrimary
                    font.pixelSize: Theme.fontBody; font.bold: true
                }
                Text {
                    font.family: Theme.fontFamily
                    text: "Continue training this model on new material."
                    color: Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                }
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    newProjectVM.baseCheckpointInput = modelData.path
                    newProjectVM.refreshPreview()
                }
            }
        }
    }

    // ---- page through the search results ----------------------------------
    // Deliberately NOT the wizard's own Back/Next (those live in the footer of
    // NewProject.qml) — these only move within the list of models.
    Row {
        id: pager
        visible: newProjectVM.baseSourceInput === "hf" && step.pageCount > 1
        anchors.left: parent.left
        anchors.bottom: preview.top
        anchors.bottomMargin: 10
        spacing: 10

        component PageBtn: Button {
            id: pb
            height: 34
            width: Math.max(90, implicitContentWidth + 24)
            background: Rectangle {
                radius: Theme.radius
                color: pb.hovered && pb.enabled ? Theme.surfaceAlt : Theme.surface
                opacity: pb.enabled ? 1.0 : 0.4
                border.color: Theme.textMuted; border.width: 1
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: pb.text
                color: Theme.textPrimary
                opacity: pb.enabled ? 1.0 : 0.5
                font.pixelSize: Theme.fontSmall
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }

        PageBtn {
            text: "◀ Previous"
            enabled: wizardModelSearch.modelPage > 0
            onClicked: {
                wizardModelSearch.setModelPage(wizardModelSearch.modelPage - 1,
                                          hideUnsupportedCheck.checked)
                step.applyRows()
            }
        }
        Text {
            font.family: Theme.fontFamily
            anchors.verticalCenter: parent.verticalCenter
            // "of 8" only counts pages of what's been FETCHED, not a real Hub
            // total (there is none) — "+" says honestly that more exist.
            text: "Page " + (wizardModelSearch.modelPage + 1) + " of " + step.pageCount
                  + (wizardModelSearch.canFetchMoreModels() ? "+" : "")
            color: Theme.textMuted
            font.pixelSize: Theme.fontSmall
        }
        PageBtn {
            // On the last page this loads the next batch from the internet
            // instead of stopping — the online library has far more models
            // than one search asks for.
            property bool onLastPage: wizardModelSearch.modelPage >= step.pageCount - 1
            text: onLastPage ? "Load more" : "Next ▶"
            enabled: !onLastPage || (wizardModelSearch.canFetchMoreModels()
                                     && !wizardModelSearch.modelSearchBusy)
            onClicked: {
                if (onLastPage) {
                    step.wantNextPage = true
                    wizardModelSearch.fetchMoreModels(step.searchQuery)
                } else {
                    wizardModelSearch.setModelPage(wizardModelSearch.modelPage + 1,
                                              hideUnsupportedCheck.checked)
                    step.applyRows()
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
        height: 170
        payload: newProjectVM.preview
    }
}
