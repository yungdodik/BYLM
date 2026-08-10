import QtQuick
import QtQuick.Controls.Basic
import ui
import "../components"

// Inference — pick one of your own trained projects, type something, and watch
// the model continue it. All real work happens in inferenceVM (off the UI
// thread); this file only binds properties and calls slots.
Item {
    id: page

    // Optional: set when pushed from the Dashboard, so the project you were
    // just training is already selected.
    property string projectPath: ""

    // ---- picker state -----------------------------------------------------
    property var projectList: []
    property var ckptList: []

    // ---- ready-made (online) model search state ----------------------------
    property string searchQuery: ""
    property int pageCount: 1
    property bool wantNextPage: false
    property string selectedModelId: ""

    // Whether the shared controls (prompt/knobs/output) have anything to work
    // with. The project branch needs a trained project; the pretrained branch
    // can always search, regardless of local projects.
    property bool showShared: inferenceVM.sourceInput === "project"
        ? page.projectList.length > 0
        : true

    // Starts a search AND shows what we have meanwhile.
    function performSearch() {
        hfList.model = modelSearch.searchModels(page.searchQuery, hideUnsupportedCheck.checked)
        page.pageCount = modelSearch.modelPageCount(hideUnsupportedCheck.checked)
    }

    // Shows what we have, without starting anything. Used when a search lands —
    // calling performSearch() there would start the next search, whose finish
    // would start the next, forever.
    function applyRows() {
        hfList.model = modelSearch.modelRows(hideUnsupportedCheck.checked)
        page.pageCount = modelSearch.modelPageCount(hideUnsupportedCheck.checked)
    }

    Connections {
        target: modelSearch
        function onModelSearchBusyChanged() {
            if (modelSearch.modelSearchBusy)
                return
            if (page.wantNextPage) {
                page.wantNextPage = false
                modelSearch.setModelPage(modelSearch.modelPage + 1,
                                          hideUnsupportedCheck.checked)
            }
            page.applyRows()
        }
    }

    NavHeader {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Inference"
        showHome: true
        onHomeClicked: page.StackView.view.pop(null)
    }

    function reloadProjects() {
        projectList = inferenceVM.projects();
        var idx = 0;
        for (var i = 0; i < projectList.length; ++i)
            if (projectList[i].path === page.projectPath) idx = i;
        projectCombo.currentIndex = projectList.length > 0 ? idx : -1;
        reloadCheckpoints();
    }

    function reloadCheckpoints() {
        var p = currentProjectPath();
        ckptList = p ? inferenceVM.checkpoints(p) : [];
        // Checkpoints come back sorted by filename, so the last entry is
        // "best.pth" when one exists and otherwise the highest-numbered epoch
        // — either way the one worth trying first.
        ckptCombo.currentIndex = ckptList.length - 1;
    }

    function currentProjectPath() {
        var i = projectCombo.currentIndex;
        return (i >= 0 && i < projectList.length) ? projectList[i].path : "";
    }

    function currentCheckpointPath() {
        var i = ckptCombo.currentIndex;
        return (i >= 0 && i < ckptList.length) ? ckptList[i].path : "";
    }

    Component.onCompleted: {
        reloadProjects()
        performSearch()
    }

    Flickable {
        id: pageFlick
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 24
        contentHeight: body.height
        clip: true

        // Nested scrolling: the model list and the output box are scrollable
        // areas INSIDE this one, and a fast wheel burst moved both at once --
        // the inner view handled it and the page scrolled out from under the
        // user anyway. Stopping at bounds does not fix it (it happens mid-list
        // too), so the page steps aside entirely while the pointer is over an
        // inner view. Nothing scrollable sits above this, so the events that
        // now propagate past it land nowhere.
        interactive: !overList.hovered && !overOutput.hovered

        Column {
            id: body
            width: parent.width
            spacing: 16

            // ---- source toggle -------------------------------------------
            Row {
                id: sourceToggle
                spacing: 10
                Repeater {
                    model: [
                        { key: "project", label: "One of my trained models" },
                        { key: "pretrained", label: "A ready-made model from the internet" }
                    ]
                    delegate: Button {
                        id: sourceBtn
                        required property var modelData
                        text: modelData.label
                        height: 42
                        width: Math.max(220, implicitContentWidth + 28)
                        enabled: !inferenceVM.busy
                        onClicked: inferenceVM.sourceInput = modelData.key
                        background: Rectangle {
                            radius: Theme.radius
                            color: inferenceVM.sourceInput === sourceBtn.modelData.key
                                   ? Theme.accent : Theme.surface
                            border.color: Theme.textMuted; border.width: 1
                        }
                        contentItem: Text {
                            font.family: Theme.fontFamily
                            text: sourceBtn.text
                            padding: 10
                            color: inferenceVM.sourceInput === sourceBtn.modelData.key
                                   ? Theme.background : Theme.textPrimary
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
            }

            // ---- nothing to run yet ------------------------------------
            Text {
                font.family: Theme.fontFamily
                width: parent.width
                visible: inferenceVM.sourceInput === "project" && page.projectList.length === 0
                text: "None of your projects has been trained yet. Train one on "
                    + "its dashboard first — inference needs saved weights to "
                    + "read from."
                color: Theme.textSecondary
                font.pixelSize: Theme.fontBody
                wrapMode: Text.WordWrap
            }

            // ---- project + checkpoint ----------------------------------
            Row {
                visible: inferenceVM.sourceInput === "project" && page.projectList.length > 0
                spacing: 16

                Column {
                    spacing: 6
                    Text {
                        font.family: Theme.fontFamily
                        text: "Project"
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall
                    }
                    AppComboBox {
                        font.family: Theme.fontFamily
                        id: projectCombo
                        width: 280
                        enabled: !inferenceVM.busy
                        model: page.projectList.map(function (p) { return p.name; })
                        onActivated: page.reloadCheckpoints()
                    }
                }

                Column {
                    spacing: 6
                    Row {
                        spacing: 6
                        Text {
                            font.family: Theme.fontFamily
                            text: "Checkpoint"
                            color: Theme.textMuted
                            font.pixelSize: Theme.fontSmall
                        }
                        InfoButton {
                            text: "A checkpoint is a snapshot of the model saved "
                                + "during training. A later one has seen more of "
                                + "your data, so it usually writes better text."
                        }
                    }
                    AppComboBox {
                        font.family: Theme.fontFamily
                        id: ckptCombo
                        width: 380
                        enabled: !inferenceVM.busy
                        model: page.ckptList.map(function (c) {
                            return (c.label || c.filename)
                                 + "  ·  loss " + c.loss;
                        })
                    }
                }
            }

            // ---- ready-made (online) model browser ----------------------
            Column {
                id: pretrainedBrowser
                visible: inferenceVM.sourceInput === "pretrained"
                width: parent.width
                spacing: 10

                Row {
                    id: searchRow
                    width: parent.width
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
                        enabled: !inferenceVM.busy
                        onTextChanged: {
                            page.searchQuery = text
                            // Debounce: wait for a pause in typing before
                            // searching online, instead of firing a request on
                            // every keystroke.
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
                        // Filtering is done on rows we already have — no new
                        // search needed.
                        onCheckedChanged: page.applyRows()
                    }
                }

                // Fires one search 350ms after the user stops typing.
                Timer {
                    id: searchDebounce
                    interval: 350
                    repeat: false
                    onTriggered: page.performSearch()
                }

                ListView {
                    id: hfList
                    width: parent.width
                    height: 300
                    clip: true
                    spacing: 8

                    // This list sits INSIDE the page's Flickable, and a fast
                    // wheel burst scrolls BOTH -- the list handles the event
                    // and the page still gets it. Rather than fight Qt's wheel
                    // delivery, take the page out of the running while the
                    // pointer is over the list: see pageFlick.interactive.
                    HoverHandler { id: overList }
                    // Assigned explicitly by performSearch()/applyRows() -- see
                    // the comment on those functions for why this can't be a
                    // plain binding.
                    model: []

                    Text {
                        anchors.centerIn: parent
                        visible: !modelSearch.modelSearchBusy && hfList.count === 0
                        font.family: Theme.fontFamily
                        width: parent.width - 24
                        wrapMode: Text.WordWrap
                        horizontalAlignment: Text.AlignHCenter
                        text: page.searchQuery.length > 0
                              ? "No models matched that search. Try different words, "
                                + "or clear the box to see the recommended picks again."
                              : "No models to show yet."
                        color: Theme.textSecondary
                        font.pixelSize: Theme.fontBody
                    }

                    Text {
                        anchors.centerIn: parent
                        visible: modelSearch.modelSearchBusy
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
                        property bool selected: page.selectedModelId === modelData.id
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
                            enabled: card.usable && !inferenceVM.busy
                            cursorShape: card.usable ? Qt.PointingHandCursor : Qt.ArrowCursor
                            onClicked: page.selectedModelId = card.modelData.id
                        }
                    }
                }

                // ---- page through the search results ---------------------
                Row {
                    id: pager
                    visible: page.pageCount > 1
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
                        enabled: modelSearch.modelPage > 0
                        onClicked: {
                            modelSearch.setModelPage(modelSearch.modelPage - 1,
                                                      hideUnsupportedCheck.checked)
                            page.applyRows()
                        }
                    }
                    Text {
                        font.family: Theme.fontFamily
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Page " + (modelSearch.modelPage + 1) + " of " + page.pageCount
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall
                    }
                    PageBtn {
                        // On the last page this loads the next batch from the
                        // internet instead of stopping — the online library
                        // has far more models than one search asks for.
                        property bool onLastPage: modelSearch.modelPage >= page.pageCount - 1
                        text: onLastPage ? "Load more" : "Next ▶"
                        enabled: !onLastPage || (modelSearch.canFetchMoreModels()
                                                 && !modelSearch.modelSearchBusy)
                        onClicked: {
                            if (onLastPage) {
                                page.wantNextPage = true
                                modelSearch.fetchMoreModels(page.searchQuery)
                            } else {
                                modelSearch.setModelPage(modelSearch.modelPage + 1,
                                                          hideUnsupportedCheck.checked)
                                page.applyRows()
                            }
                        }
                    }
                }

                Text {
                    font.family: Theme.fontFamily
                    width: parent.width
                    text: "If this model isn't already saved on your computer, pressing "
                        + "Generate will download it first. That can be several "
                        + "gigabytes and take a while, depending on your internet "
                        + "connection — it only happens once per model."
                    color: Theme.textMuted
                    font.pixelSize: Theme.fontSmall
                    wrapMode: Text.WordWrap
                }
            }

            // ---- prompt -------------------------------------------------
            Text {
                font.family: Theme.fontFamily
                visible: page.showShared
                text: "Your text"
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall
            }
            Rectangle {
                visible: page.showShared
                width: parent.width
                height: 100
                radius: Theme.radius
                color: Theme.surface
                border.color: Theme.surfaceAlt
                border.width: 1
                TextArea {
                    font.family: Theme.fontFamily
                    id: promptField
                    anchors.fill: parent
                    anchors.margins: 10
                    enabled: !inferenceVM.busy
                    wrapMode: TextArea.Wrap
                    color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                    placeholderText: "Write the start of a sentence and the model will continue it…"
                    placeholderTextColor: Theme.textMuted
                    background: null
                }
            }

            // ---- knobs --------------------------------------------------
            Row {
                visible: page.showShared
                spacing: 30

                Column {
                    spacing: 6
                    Row {
                        spacing: 6
                        Text {
                            font.family: Theme.fontFamily
                            text: "How much to write"
                            color: Theme.textMuted
                            font.pixelSize: Theme.fontSmall
                        }
                        InfoButton {
                            text: "How many word-pieces the model adds before it "
                                + "stops. More means a longer answer and a longer wait."
                        }
                    }
                    SpinBox {
                        font.family: Theme.fontFamily
                        id: lengthSpin
                        from: 1
                        to: 512
                        value: 60
                        // Typing beats 450 presses of the plus button. Every
                        // other SpinBox in the app is already editable.
                        editable: true
                        enabled: !inferenceVM.busy
                    }
                }

                Column {
                    spacing: 6
                    Row {
                        spacing: 6
                        Text {
                            font.family: Theme.fontFamily
                            text: "Creativity: " + tempSlider.value.toFixed(2)
                            color: Theme.textMuted
                            font.pixelSize: Theme.fontSmall
                        }
                        InfoButton {
                            text: "Low means the model always picks the word it "
                                + "thinks is most likely — safe, but repetitive. "
                                + "High means it takes more chances, so the text "
                                + "is more varied but wanders more."
                        }
                    }
                    Slider {
                        id: tempSlider
                        width: 220
                        from: 0.0
                        to: 1.5
                        value: 0.8
                        stepSize: 0.05
                        enabled: !inferenceVM.busy
                    }
                }

                Row {
                    spacing: 6
                    AppCheckBox {
                        id: fasterGenCheck
                        text: "Faster generation"
                        checked: true
                        enabled: !inferenceVM.busy
                    }
                    InfoButton {
                        text: "The model writes one word at a time, and normally "
                            + "re-reads everything it has written so far before "
                            + "adding the next word. This lets it remember its own "
                            + "work instead, so each new word only takes a moment "
                            + "— same text, faster, using a bit more memory."
                    }
                }
            }

            // ---- actions ------------------------------------------------
            Row {
                visible: page.showShared
                spacing: 10

                InfButton {
                    text: "Generate"
                    primary: true
                    enabled: !inferenceVM.busy && (inferenceVM.sourceInput === "project"
                        ? page.currentCheckpointPath() !== ""
                        : page.selectedModelId !== "")
                    onClicked: {
                        if (inferenceVM.sourceInput === "project") {
                            inferenceVM.generate(
                                page.currentProjectPath(),
                                page.currentCheckpointPath(),
                                promptField.text,
                                lengthSpin.value,
                                tempSlider.value,
                                40,   // top-k: a sane fixed default, not worth its own knob
                                fasterGenCheck.checked)
                        } else {
                            inferenceVM.generateFromHub(
                                page.selectedModelId,
                                promptField.text,
                                lengthSpin.value,
                                tempSlider.value,
                                40,   // top-k: a sane fixed default, not worth its own knob
                                fasterGenCheck.checked)
                        }
                    }
                }
                InfButton {
                    text: "Stop"
                    enabled: inferenceVM.busy
                    onClicked: inferenceVM.stop()
                }
                InfButton {
                    text: "Clear"
                    enabled: !inferenceVM.busy
                    onClicked: inferenceVM.clear()
                }
            }

            // ---- output -------------------------------------------------
            Text {
                font.family: Theme.fontFamily
                visible: page.showShared
                text: inferenceVM.status !== "" ? inferenceVM.status : "Output"
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall
            }
            Rectangle {
                visible: page.showShared
                width: parent.width
                height: 220
                radius: Theme.radius
                color: "#0b1219"
                border.color: Theme.surfaceAlt
                border.width: 1

                // ponytail: no auto-scroll — a few hundred words fit and the
                // user can drag. Add one if longer outputs land.
                ScrollView {
                    anchors.fill: parent
                    anchors.margins: 10
                    clip: true
                    // Same nested-scroll problem as hfList.
                    HoverHandler { id: overOutput }
                    TextArea {
                        font.family: Theme.fontFamily
                        readOnly: true
                        wrapMode: TextArea.Wrap
                        selectByMouse: true
                        color: Theme.textPrimary
                        font.pixelSize: Theme.fontBody
                        background: null
                        text: promptField.text + inferenceVM.output
                    }
                }
            }

            Text {
                font.family: Theme.fontFamily
                width: parent.width
                visible: page.showShared && inferenceVM.sourceInput === "project"
                text: "A model this small, trained on your own machine, writes "
                    + "text that mostly will not make sense. That is normal — it "
                    + "is learning the shape of language, not facts."
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall
                wrapMode: Text.WordWrap
            }
        }
    }

    // Themed button, local to this page (same shape as the Dashboard's).
    component InfButton: Button {
        id: btn
        property bool primary: false
        width: Math.max(120, implicitContentWidth + 32)
        height: 44
        background: Rectangle {
            radius: Theme.radius
            color: !btn.enabled ? Theme.surface
                 : btn.primary ? (btn.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent)
                 : (btn.hovered ? Theme.surfaceAlt : Theme.surface)
            border.color: btn.primary ? "transparent" : Theme.textMuted
            border.width: 1
        }
        contentItem: Text {
            font.family: Theme.fontFamily
            text: btn.text
            color: !btn.enabled ? Theme.textMuted
                 : btn.primary ? Theme.background : Theme.textPrimary
            font.bold: btn.primary
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }
}
