import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import ui
import "../../components"

// Step 3 — pick a dataset. Sets newProjectVM.datasetInput (Hub/catalog) or
// calls newProjectVM.pick(path) (local); on Next the VM downloads/reads it
// (off-thread) and writes dataset_name/dataset_source to config.json.
//
// Three ways in:
//   * catalog — the short hand-picked list that ships with the app, which is
//               the beginner path and stays the default.
//   * browse  — search all of HuggingFace (datasetSearch). Clicking a result
//               checks what is really inside it before it can be chosen, which
//               takes a second or two and downloads none of the data.
//   * local   — the user's own file or folder (spec §5). Nothing is copied;
//               BYLM reads straight from where the user put it.
//
// Selecting a dataset loads a few real rows into the PreviewPane (off-thread),
// restoring the sample preview the old DatasetDialog had.
Item {
    id: step

    property string mode: "catalog"
    property string searchQuery: ""

    // How many pages the current results fill, read back after every change:
    // searchDatasets()/datasetRows() are plain slot calls with no notify
    // signal, so a binding would only ever evaluate once (same as ModelStep).
    property int pageCount: 1
    property bool wantNextPage: false

    // The row the user clicked in browse mode, and the version chosen for it
    // when the collection ships several.
    property string pickedId: ""
    property string pickedConfig: ""

    // ---- local ("My own dataset") UI-only state ----------------------------
    // "Change…" re-shows the drop zone without touching the VM's selection —
    // only a new pick()/drop actually replaces it.
    property bool changingLocal: false

    // ---- the column choice (spec §4.2) — shared by local AND browse --------
    // [{name, sample, ticked}] from newProjectVM.columnOptions(); "plain" or
    // "instruct" mirrors config.json's dataset_columns.mode.
    property var columnsModel: []
    property string colMode: "plain"
    property string promptCol: ""
    property string contextCol: ""
    property string answerCol: ""

    function refreshColumns() {
        var rows = step.mode === "browse"
                   ? newProjectVM.columnOptions(datasetSearch.details || {})
                   : newProjectVM.columnOptions()
        step.columnsModel = rows
        var choice = newProjectVM.datasetColumns || {}
        if (choice.mode === "instruct") {
            step.colMode = "instruct"
            step.promptCol = choice.prompt || ""
            step.contextCol = choice.context || ""
            step.answerCol = choice.answer || ""
        } else {
            step.colMode = "plain"
        }
    }

    // Pushes the CURRENT UI state to the VM as an explicit override — never
    // called just from re-reading the guess, only from a real user edit. The
    // choice DICT is assembled by the VM (spec §4.1's "no third format" is a
    // rule about the stored value, so the view must not build it).
    function applyColumnChoice() {
        var cols = []
        for (var i = 0; i < step.columnsModel.length; i++)
            if (step.columnsModel[i].ticked) cols.push(step.columnsModel[i].name)
        newProjectVM.applyColumnChoice(step.colMode, cols, step.promptCol,
                                       step.contextCol, step.answerCol)
    }

    function performSearch() {
        hfList.model = datasetSearch.searchDatasets(step.searchQuery, hideUnsupportedCheck.checked)
        step.pageCount = datasetSearch.pageCount(hideUnsupportedCheck.checked)
    }

    // Shows what we have without starting anything — calling performSearch()
    // when a search lands would start the next one, forever.
    function applyRows() {
        hfList.model = datasetSearch.datasetRows(hideUnsupportedCheck.checked)
        step.pageCount = datasetSearch.pageCount(hideUnsupportedCheck.checked)
    }

    Component.onCompleted: {
        newProjectVM.refreshPreview()
        step.refreshColumns()
    }
    onModeChanged: step.refreshColumns()

    Connections {
        target: newProjectVM
        // The local selection parse (pick()/reReadDataset()) landed or failed.
        function onDatasetParseChanged() { step.refreshColumns() }
    }

    Connections {
        target: datasetSearch
        function onBusyChanged() {
            if (datasetSearch.busy)
                return
            if (step.wantNextPage) {
                step.wantNextPage = false
                datasetSearch.setPage(datasetSearch.page + 1, hideUnsupportedCheck.checked)
            }
            step.applyRows()
        }
        // The real check landed. Only a dataset that passed it becomes the
        // wizard's choice — anything else leaves the previous choice alone and
        // shows its reason in the strip below.
        function onDetailsChanged() {
            var d = datasetSearch.details
            step.refreshColumns()
            if (d.checking || !d.supported || d.id !== step.pickedId)
                return
            newProjectVM.datasetInput = datasetSearch.selectionFor(d.id, d.config || "")
            newProjectVM.refreshPreview()
        }
    }

    // The app's first file dialog (spec §5.2) — stays QtQuick.Dialogs, no
    // QtWidgets: FileDialog and FolderDialog both funnel into the SAME
    // pick(path), which runs the one is_dir() check.
    FileDialog {
        id: fileDialog
        title: "Choose a file"
        nameFilters: ["Text and data files (*.txt *.md *.csv *.tsv *.xlsx *.json *.jsonl)",
                      "All files (*)"]
        onAccepted: { step.changingLocal = false; newProjectVM.pick(String(fileDialog.selectedFile)) }
    }
    FolderDialog {
        id: folderDialog
        title: "Choose a folder"
        onAccepted: { step.changingLocal = false; newProjectVM.pick(String(folderDialog.selectedFolder)) }
    }

    // The notice stack (spec §5.3) — one shared component, ordered by
    // newProjectVM.datasetNotices: refusal -> warning -> info -> muted ->
    // collapsible. Shared between the local panel below.
    component Notices: Column {
        id: noticesCol
        spacing: 6
        Repeater {
            model: newProjectVM.datasetNotices
            delegate: Column {
                id: noticeRow
                required property var modelData
                width: noticesCol.width
                spacing: 3
                property bool open: false
                Text {
                    font.family: Theme.fontFamily
                    width: noticeRow.width
                    wrapMode: Text.WordWrap
                    text: (noticeRow.modelData.kind === "refusal" ? "⚠  " : "")
                          + (noticeRow.modelData.kind === "collapsible"
                             ? (noticeRow.open ? "▾  " : "▸  ")
                               + (noticeRow.modelData.items || []).length
                               + ((noticeRow.modelData.items || []).length !== 1 ? " files" : " file")
                               + " couldn't be read"
                             : noticeRow.modelData.text)
                    color: noticeRow.modelData.kind === "refusal" ? Theme.accentAlt
                           : noticeRow.modelData.kind === "muted" ? Theme.textMuted
                           : noticeRow.modelData.kind === "collapsible" ? Theme.accentAlt
                           : Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                    MouseArea {
                        anchors.fill: parent
                        enabled: noticeRow.modelData.kind === "collapsible"
                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                        onClicked: noticeRow.open = !noticeRow.open
                    }
                }
                Repeater {
                    model: (noticeRow.modelData.kind === "collapsible" && noticeRow.open)
                           ? noticeRow.modelData.items : []
                    delegate: Text {
                        required property var modelData
                        font.family: Theme.fontFamily
                        leftPadding: 18
                        width: noticeRow.width
                        wrapMode: Text.WordWrap
                        text: "· " + modelData.name + " — " + modelData.reason
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall - 1
                    }
                }
            }
        }
    }

    // The column choice (spec §4.2) — one component, three faces: a checkbox
    // list + mode switch when there ARE real columns to choose from; nothing
    // at all otherwise (plain text shows nothing; a mixed-header folder's
    // explanation already came through Notices above, so there's nothing
    // left to add here either).
    component Columns: Column {
        id: colsRoot
        spacing: 8
        visible: step.columnsModel.length > 0

        Row {
            spacing: 10
            Button {
                id: modePlainBtn
                text: "One column of writing"
                height: 36
                width: implicitContentWidth + 24
                background: Rectangle {
                    radius: Theme.radius
                    color: step.colMode === "plain" ? Theme.accent : Theme.surface
                    border.color: Theme.textMuted; border.width: 1
                }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: modePlainBtn.text
                    padding: 8
                    color: step.colMode === "plain" ? Theme.onAccent : Theme.textPrimary
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
                onClicked: { step.colMode = "plain"; step.applyColumnChoice() }
            }
            Button {
                id: modeInstructBtn
                text: "A question and its answer in two columns"
                height: 36
                width: implicitContentWidth + 24
                background: Rectangle {
                    radius: Theme.radius
                    color: step.colMode === "instruct" ? Theme.accent : Theme.surface
                    border.color: Theme.textMuted; border.width: 1
                }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: modeInstructBtn.text
                    padding: 8
                    color: step.colMode === "instruct" ? Theme.onAccent : Theme.textPrimary
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
                onClicked: { step.colMode = "instruct"; step.applyColumnChoice() }
            }
            InfoButton {
                anchors.verticalCenter: parent.verticalCenter
                text: "“One column of writing” trains the model to continue "
                      + "text like this. “Question and answer” trains it to reply "
                      + "— pick which column holds the question and which holds the answer."
            }
        }

        Column {
            visible: step.colMode === "plain"
            width: colsRoot.width
            spacing: 2
            Repeater {
                model: step.columnsModel
                delegate: Row {
                    required property var modelData
                    required property int index
                    width: colsRoot.width
                    spacing: 8
                    AppCheckBox {
                        text: ""
                        checked: modelData.ticked
                        onCheckedChanged: {
                            step.columnsModel[index].ticked = checked
                            step.applyColumnChoice()
                        }
                    }
                    Text {
                        font.family: Theme.fontFamily
                        anchors.verticalCenter: parent.verticalCenter
                        width: colsRoot.width - 40
                        elide: Text.ElideRight
                        text: modelData.name + (modelData.sample ? "  —  " + modelData.sample : "")
                        color: Theme.textSecondary
                        font.pixelSize: Theme.fontSmall
                    }
                }
            }
        }

        Row {
            visible: step.colMode === "instruct"
            spacing: 14
            Column {
                spacing: 2
                Text { font.family: Theme.fontFamily; text: "Question"
                       color: Theme.textMuted; font.pixelSize: Theme.fontSmall - 1 }
                AppComboBox {
                    width: 190; height: 36
                    model: step.columnsModel.map(function(r) { return r.name })
                    currentIndex: model.indexOf(step.promptCol)
                    onActivated: { step.promptCol = currentText; step.applyColumnChoice() }
                }
            }
            Column {
                spacing: 2
                Text { font.family: Theme.fontFamily; text: "Context (optional)"
                       color: Theme.textMuted; font.pixelSize: Theme.fontSmall - 1 }
                AppComboBox {
                    width: 190; height: 36
                    model: [""].concat(step.columnsModel.map(function(r) { return r.name }))
                    currentIndex: model.indexOf(step.contextCol)
                    onActivated: { step.contextCol = currentText; step.applyColumnChoice() }
                }
            }
            Column {
                spacing: 2
                Text { font.family: Theme.fontFamily; text: "Answer"
                       color: Theme.textMuted; font.pixelSize: Theme.fontSmall - 1 }
                AppComboBox {
                    width: 190; height: 36
                    model: step.columnsModel.map(function(r) { return r.name })
                    currentIndex: model.indexOf(step.answerCol)
                    onActivated: { step.answerCol = currentText; step.applyColumnChoice() }
                }
            }
        }
    }

    Text {
        font.family: Theme.fontFamily
        id: hint
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        wrapMode: Text.WordWrap
        text: "Choose a dataset to train on. It downloads (or reads) when you press Next."
        color: Theme.textSecondary
        font.pixelSize: Theme.fontBody
    }

    // ---- where to pick from -------------------------------------------------
    Row {
        id: sourceToggle
        objectName: "sourceToggle"
        anchors.top: hint.bottom
        anchors.topMargin: 10
        anchors.left: parent.left
        spacing: 10
        Repeater {
            model: [
                { key: "catalog", label: "Recommended for a first model" },
                { key: "browse", label: "Search all datasets online" },
                { key: "local", label: "My own dataset" }
            ]
            delegate: Button {
                id: sourceBtn
                required property var modelData
                text: modelData.label
                height: 42
                width: Math.max(200, implicitContentWidth + 28)
                onClicked: {
                    step.mode = modelData.key
                    if (step.mode === "browse" && hfList.count === 0)
                        step.performSearch()
                }
                background: Rectangle {
                    radius: Theme.radius
                    color: step.mode === sourceBtn.modelData.key ? Theme.accent : Theme.surface
                    border.color: Theme.textMuted; border.width: 1
                }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: sourceBtn.text
                    padding: 10
                    color: step.mode === sourceBtn.modelData.key
                           ? Theme.onAccent : Theme.textPrimary
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
        InfoButton {
            anchors.verticalCenter: parent.verticalCenter
            text: "The recommended list is a handful of datasets known to work "
                  + "well for a first model. Searching online opens the whole "
                  + "public library. “My own dataset” reads a file or a folder "
                  + "on this computer — nothing leaves your machine."
        }
    }

    // ---- the hand-picked catalog -------------------------------------------
    ListView {
        id: list
        visible: step.mode === "catalog"
        anchors.top: sourceToggle.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: catalogColumns.top
        anchors.bottomMargin: 12
        clip: true
        spacing: 8
        model: newProjectVM.datasets()

        delegate: Rectangle {
            id: catalogCard
            required property var modelData
            width: ListView.view.width - 8
            // Grown to fit the description instead of clipping it — see the
            // matching browse-mode card below.
            height: catalogCol.implicitHeight + 24
            radius: Theme.radius
            property bool selected: newProjectVM.datasetInput === modelData.key
            color: selected ? Theme.surfaceAlt : Theme.surface
            border.width: selected ? 2 : 1
            border.color: selected ? Theme.accent : Theme.textMuted

            Column {
                id: catalogCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 12
                spacing: 3
                Text {
                    font.family: Theme.fontFamily
                    text: modelData.name + "   ·   " + modelData.size + "   ·   " + modelData.samples + " samples"
                    color: catalogCard.selected ? Theme.accent : Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                    font.bold: true
                }
                Text {
                    font.family: Theme.fontFamily
                    text: modelData.description
                    color: Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                    width: parent.width
                    wrapMode: Text.WordWrap
                }
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    step.pickedId = ""
                    newProjectVM.datasetInput = modelData.key
                    newProjectVM.refreshPreview()
                }
            }
        }
    }

    // Catalog presets are pre-vetted: always exactly one column of writing,
    // nothing to change (spec §4.2) — kept visible so the control doesn't
    // appear and disappear as the user clicks between sources.
    Row {
        id: catalogColumns
        visible: step.mode === "catalog" && newProjectVM.datasetInput !== ""
        height: visible ? 30 : 0
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 12
        spacing: 8
        AppCheckBox { text: ""; checked: true; enabled: false }
        Text {
            font.family: Theme.fontFamily
            anchors.verticalCenter: parent.verticalCenter
            text: "This dataset is ready to use — its writing is already picked for you."
            color: Theme.textMuted
            font.pixelSize: Theme.fontSmall
        }
    }

    // ---- online dataset search ----------------------------------------------
    Row {
        id: searchRow
        visible: step.mode === "browse"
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
            placeholderText: "Search datasets by name, e.g. \"stories\""
            color: Theme.textPrimary
            placeholderTextColor: Theme.textMuted
            font.pixelSize: Theme.fontBody
            selectByMouse: true
            onTextChanged: {
                step.searchQuery = text
                searchDebounce.restart()   // wait for a pause in typing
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
            text: "Hide datasets this app can't use"
            checked: true
            onCheckedChanged: step.applyRows()   // filters rows we already have
        }
    }

    Timer {
        id: searchDebounce
        interval: 350
        repeat: false
        onTriggered: step.performSearch()
    }

    ListView {
        id: hfList
        visible: step.mode === "browse"
        anchors.top: searchRow.bottom
        anchors.topMargin: 12
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: pager.top
        anchors.bottomMargin: 8
        clip: true
        spacing: 8
        model: []          // assigned explicitly, see performSearch()

        Text {
            anchors.centerIn: parent
            visible: !datasetSearch.busy && hfList.count === 0
            font.family: Theme.fontFamily
            width: parent.width - 24
            wrapMode: Text.WordWrap
            horizontalAlignment: Text.AlignHCenter
            text: step.searchQuery.length > 0
                  ? "No datasets matched that search. Try different words, or "
                    + "clear the box to see the most-used ones."
                  : "No datasets to show yet."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        Text {
            anchors.centerIn: parent
            visible: datasetSearch.busy
            font.family: Theme.fontFamily
            text: "Searching the online dataset library…"
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        delegate: Rectangle {
            id: card
            required property var modelData
            width: ListView.view.width - 8
            // Grows to fit the full description (no more 2-line cap) so a
            // longer description reads whole instead of clipping.
            height: cardCol.implicitHeight + 24
            radius: Theme.radius
            property bool selected: step.pickedId === modelData.id
            property bool usable: modelData.supported !== false
            color: selected ? Theme.surfaceAlt : Theme.surface
            border.width: selected ? 2 : 1
            border.color: selected ? Theme.accent : Theme.textMuted
            opacity: usable ? 1.0 : 0.5

            Column {
                id: cardCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 12
                spacing: 3
                Text {
                    font.family: Theme.fontFamily
                    text: card.modelData.name
                    color: card.selected ? Theme.accent : Theme.textPrimary
                    font.pixelSize: Theme.fontBody; font.bold: true
                    width: parent.width
                    elide: Text.ElideRight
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
                    step.pickedId = card.modelData.id
                    step.pickedConfig = ""
                    datasetSearch.inspect(card.modelData.id, "")
                }
            }
        }
    }

    // ---- page through the search results ------------------------------------
    // Not the wizard's Back/Next (those live in NewProject.qml's footer) —
    // these only move within the list of datasets.
    Row {
        id: pager
        visible: step.mode === "browse" && step.pageCount > 1
        anchors.left: parent.left
        anchors.bottom: detail.top
        anchors.bottomMargin: 8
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
            enabled: datasetSearch.page > 0
            onClicked: {
                datasetSearch.setPage(datasetSearch.page - 1, hideUnsupportedCheck.checked)
                step.applyRows()
            }
        }
        Text {
            font.family: Theme.fontFamily
            anchors.verticalCenter: parent.verticalCenter
            // "of 8" is only how many pages of what we've FETCHED so far, not
            // how many exist on the Hub (which has no total-count API) — a "+"
            // says honestly that there's more without claiming a real total.
            text: "Page " + (datasetSearch.page + 1) + " of " + step.pageCount
                  + (datasetSearch.canFetchMore() ? "+" : "")
            color: Theme.textMuted
            font.pixelSize: Theme.fontSmall
        }
        PageBtn {
            // On the last page this asks the internet for more instead of
            // stopping — the library holds far more than one search fetches.
            property bool onLastPage: datasetSearch.page >= step.pageCount - 1
            text: onLastPage ? "Load more" : "Next ▶"
            enabled: !onLastPage || (datasetSearch.canFetchMore() && !datasetSearch.busy)
            onClicked: {
                if (onLastPage) {
                    step.wantNextPage = true
                    datasetSearch.fetchMore(step.searchQuery)
                } else {
                    datasetSearch.setPage(datasetSearch.page + 1, hideUnsupportedCheck.checked)
                    step.applyRows()
                }
            }
        }
    }

    // ---- what the clicked dataset really contains ---------------------------
    Rectangle {
        id: detail
        visible: step.mode === "browse" && step.pickedId !== ""
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 10
        height: visible ? detailCol.implicitHeight + 24 : 0
        radius: Theme.radius
        color: Theme.surface
        border.width: 1
        border.color: Theme.textMuted

        readonly property var d: datasetSearch.details
        readonly property var versions: (detail.d.configs || [])

        Column {
            id: detailCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 12
            spacing: 8

            Row {
                width: parent.width
                spacing: 12

                Column {
                    width: parent.width - (versionBox.visible ? versionBox.width + 12 : 0)
                    spacing: 3
                    Text {
                        font.family: Theme.fontFamily
                        text: step.pickedId
                        color: Theme.textPrimary
                        font.pixelSize: Theme.fontBody
                        font.bold: true
                        width: parent.width
                        elide: Text.ElideRight
                    }
                    Text {
                        font.family: Theme.fontFamily
                        width: parent.width
                        wrapMode: Text.WordWrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        font.pixelSize: Theme.fontSmall
                        color: detail.d.supported ? Theme.textSecondary : Theme.accentAlt
                        text: {
                            if (detail.d.checking)
                                return "Checking what is inside this dataset…"
                            if (!detail.d.supported)
                                return detail.d.reason || ""
                            // "writing in: X" used to live here — the column
                            // control below says that now (spec §5.3).
                            var line = "Ready to use · "
                                     + Number(detail.d.rows).toLocaleString(Qt.locale(), "f", 0)
                                     + " rows · " + detail.d.size_label
                            return detail.d.warning ? line + "\n" + detail.d.warning : line
                        }
                    }
                }

                // Some collections ship several versions and refuse to load until
                // one is chosen (WikiText is the classic: a small one and a big one).
                AppComboBox {
                    id: versionBox
                    visible: detail.versions.length > 0
                    anchors.verticalCenter: parent.verticalCenter
                    width: 220
                    height: 40
                    model: detail.versions
                    onActivated: {
                        step.pickedConfig = versionBox.currentText
                        datasetSearch.inspect(step.pickedId, versionBox.currentText)
                    }
                }
            }

            Columns {
                width: detailCol.width
                visible: !detail.d.checking && detail.d.supported === true
                         && step.columnsModel.length > 0
            }
        }
    }

    // ---- "My own dataset" ----------------------------------------------------
    Item {
        id: localPanel
        visible: step.mode === "local"
        anchors.top: sourceToggle.bottom
        anchors.topMargin: 14
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: preview.top
        anchors.bottomMargin: 12

        readonly property bool empty: newProjectVM.datasetPath === "" || step.changingLocal === "" || step.changingLocal

        Rectangle {
            id: dropZone
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: localPanel.empty ? 150 : 52
            radius: Theme.radius
            color: "transparent"
            border.width: localPanel.empty ? 2 : 1
            border.color: localPanel.empty ? Theme.accent : Theme.textMuted
            Behavior on height { NumberAnimation { duration: 120 } }

            DropArea {
                anchors.fill: parent
                enabled: localPanel.empty
                onDropped: function(drop) {
                    if (drop.urls.length > 0) {
                        step.changingLocal = false
                        newProjectVM.pick(String(drop.urls[0]))
                    }
                }
            }

            Column {
                anchors.centerIn: parent
                visible: localPanel.empty
                spacing: 8
                Text {
                    font.family: Theme.fontFamily
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "Drag a file or a folder here"
                    color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                }
                Row {
                    anchors.horizontalCenter: parent.horizontalCenter
                    spacing: 4
                    Text {
                        font.family: Theme.fontFamily
                        text: "…or "
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall
                    }
                    Text {
                        font.family: Theme.fontFamily
                        text: "browse for a file"
                        color: Theme.accent
                        font.pixelSize: Theme.fontSmall
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: fileDialog.open()
                        }
                    }
                    Text {
                        font.family: Theme.fontFamily
                        text: "  ·  "
                        color: Theme.textMuted
                        font.pixelSize: Theme.fontSmall
                    }
                    Text {
                        font.family: Theme.fontFamily
                        text: "browse for a folder"
                        color: Theme.accent
                        font.pixelSize: Theme.fontSmall
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: folderDialog.open()
                        }
                    }
                }
                Text {
                    font.family: Theme.fontFamily
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "BYLM reads .txt .md .csv .tsv .xlsx .json .jsonl"
                    color: Theme.textMuted
                    font.pixelSize: Theme.fontSmall - 1
                }
            }

            // The collapsed chip (spec §5.3): icon says file vs folder, the
            // elided path, Change… (re-shows the zone above) and Re-read
            // (re-runs the parse — there's no cache, spec §5.3).
            Row {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 10
                visible: !localPanel.empty
                Text {
                    font.family: Theme.fontFamily
                    anchors.verticalCenter: parent.verticalCenter
                    width: parent.width - 160
                    elide: Text.ElideMiddle
                    text: (newProjectVM.datasetIsDir ? "📁  " : "📄  ") + newProjectVM.datasetPath
                    color: Theme.textPrimary
                    font.pixelSize: Theme.fontSmall
                }
                Text {
                    font.family: Theme.fontFamily
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Change…"
                    color: Theme.accent
                    font.pixelSize: Theme.fontSmall
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: step.changingLocal = true
                    }
                }
                Text {
                    font.family: Theme.fontFamily
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Re-read"
                    color: Theme.accent
                    font.pixelSize: Theme.fontSmall
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: newProjectVM.reReadDataset()
                    }
                }
            }
        }

        // Refusal states keep the panel and chip visible (Change… stays
        // reachable) and hide only the column choice — the summary/notices
        // are empty on a refusal anyway (VM), so nothing extra to gate here.
        Flickable {
            anchors.top: dropZone.bottom
            anchors.topMargin: 14
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            clip: true
            contentHeight: belowCol.height
            boundsBehavior: Flickable.StopAtBounds
            visible: newProjectVM.datasetPath !== "" && !step.changingLocal

            Column {
                id: belowCol
                width: parent.width
                spacing: 10

                Text {
                    font.family: Theme.fontFamily
                    visible: newProjectVM.datasetSummary !== ""
                    text: newProjectVM.datasetSummary
                    color: Theme.accent
                    font.pixelSize: Theme.fontBody
                    font.bold: true
                }

                Notices { width: belowCol.width }

                Rectangle {
                    width: belowCol.width; height: 1; color: Theme.surfaceAlt
                    visible: step.columnsModel.length > 0
                }

                Columns { width: belowCol.width }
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
