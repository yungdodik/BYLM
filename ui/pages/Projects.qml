import QtQuick
import QtQuick.Controls.Basic
import ui
import "../components"

// My Projects — lists real projects from ProjectsModel (name + stage-aware
// summary). Row click = Launch (resume wizard if unfinished, else Dashboard).
// A 3-dot menu offers Launch / Rename / Delete / Properties. Training is never
// started from here. All logic lives in ProjectsModel / AppController (Python).
Item {
    id: page

    // The row the 3-dot menu / popups currently act on.
    property string selName: ""
    property string selPath: ""
    property var selProps: ({})

    // Re-read the project list every time this page is shown. The model is built
    // once at app start, so without this a project created in THIS session never
    // appeared until a restart. onCompleted covers a fresh push; StackView's
    // activated signal covers the case where the page instance is reused.
    function reloadProjects() {
        if (typeof projectsModel !== "undefined") projectsModel.refresh()
    }
    Component.onCompleted: reloadProjects()
    StackView.onActivated: reloadProjects()

    NavHeader {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: "My Projects"
        showHome: true
        onHomeClicked: page.StackView.view.pop(null)
    }

    // Surface controller/model errors (e.g. duplicate rename name).
    Connections {
        target: (typeof projectsModel !== "undefined") ? projectsModel : null
        function onErrorChanged(msg) { renameError.text = msg }
    }

    Text {
        font.family: Theme.fontFamily
        id: emptyLabel
        visible: list.count === 0
        anchors.centerIn: parent
        text: "No projects yet — start a new one from Home."
        color: Theme.textMuted
        font.pixelSize: Theme.fontBody
    }

    ListView {
        id: list
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 30
        spacing: 12
        clip: true
        model: (typeof projectsModel !== "undefined") ? projectsModel : null

        delegate: Rectangle {
            id: row
            required property string name
            required property string summary
            required property string path
            required property string stage
            required property string edited
            width: ListView.view.width
            height: 72
            radius: Theme.radius
            color: rowMouse.containsMouse ? Theme.surfaceAlt : Theme.surface
            Behavior on color { ColorAnimation { duration: Theme.animDuration } }

            // Last-edited stamp, right-aligned before the 3-dot menu. Rows are
            // sorted newest-first, so this is the column that explains the order.
            Text {
                font.family: Theme.fontFamily
                id: editedLabel
                anchors.right: menuBtn.left
                anchors.rightMargin: 14
                anchors.verticalCenter: parent.verticalCenter
                text: row.edited
                color: Theme.textMuted
                font.pixelSize: Theme.fontSmall
            }

            Column {
                anchors.left: parent.left
                anchors.leftMargin: 20
                anchors.right: editedLabel.left
                anchors.rightMargin: 12
                anchors.verticalCenter: parent.verticalCenter
                spacing: 4
                Text {
                    font.family: Theme.fontFamily
                    text: row.name
                    color: Theme.textPrimary
                    font.pixelSize: Theme.fontBody
                    font.bold: true
                    elide: Text.ElideRight
                    width: parent.width
                }
                Text {
                    font.family: Theme.fontFamily
                    text: row.summary
                    color: Theme.textSecondary
                    font.pixelSize: Theme.fontSmall
                    elide: Text.ElideRight
                    width: parent.width
                }
            }

            MouseArea {
                id: rowMouse
                anchors.fill: parent
                hoverEnabled: true
                // Row click = Launch (Dashboard if configured, else resume wizard).
                onClicked: appController.launchProject(row.path)
            }

            // 3-dot menu button (kept above the row MouseArea).
            Button {
                id: menuBtn
                anchors.right: parent.right
                anchors.rightMargin: 12
                anchors.verticalCenter: parent.verticalCenter
                width: 40; height: 40
                text: "⋮"
                onClicked: {
                    page.selName = row.name
                    page.selPath = row.path
                    rowMenu.popup(menuBtn, Qt.point(0, menuBtn.height))
                }
                background: Rectangle {
                    radius: Theme.radius
                    color: menuBtn.hovered ? Theme.surface : "transparent"
                }
                contentItem: Text {
                    font.family: Theme.fontFamily
                    text: menuBtn.text
                    color: Theme.textPrimary
                    font.pixelSize: 22
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
    }

    // Shared 3-dot menu, positioned over the clicked button.
    Menu {
        id: rowMenu
        MenuItem {
            text: "Launch"
            onTriggered: appController.launchProject(page.selPath)
        }
        MenuItem {
            text: "Rename"
            onTriggered: {
                renameField.text = page.selName
                renameError.text = ""
                renamePopup.open()
            }
        }
        MenuItem {
            text: "Delete"
            onTriggered: deletePopup.open()
        }
        MenuItem {
            text: "Properties"
            onTriggered: {
                page.selProps = projectsModel.projectProperties(page.selPath)
                propsPopup.open()
            }
        }
    }

    // ---- Rename popup (inline text) --------------------------------------
    Popup {
        id: renamePopup
        anchors.centerIn: Overlay.overlay
        modal: true
        width: 420
        padding: 24
        background: Rectangle { radius: Theme.radius; color: Theme.surface
                                border.color: Theme.textMuted; border.width: 1 }
        Column {
            width: parent.width
            spacing: 14
            Text { font.family: Theme.fontFamily; text: "Rename project"; color: Theme.textPrimary
                   font.pixelSize: Theme.fontBody; font.bold: true }
            TextField {
                font.family: Theme.fontFamily
                id: renameField
                width: parent.width
                color: Theme.textPrimary
                selectByMouse: true
                background: Rectangle { radius: Theme.radius; color: Theme.background
                                        border.color: Theme.textMuted; border.width: 1 }
            }
            Text { font.family: Theme.fontFamily; id: renameError; text: ""; color: "#e06c6c"
                   font.pixelSize: Theme.fontSmall; visible: text.length > 0 }
            Row {
                spacing: 10
                anchors.right: parent.right
                Button {
                    text: "Cancel"
                    onClicked: renamePopup.close()
                }
                Button {
                    text: "Save"
                    enabled: renameField.text.length > 0 && renameField.text !== page.selName
                    onClicked: {
                        if (projectsModel.renameProject(page.selName, renameField.text))
                            renamePopup.close()
                    }
                }
            }
        }
    }

    // ---- Delete confirm popup --------------------------------------------
    Popup {
        id: deletePopup
        anchors.centerIn: Overlay.overlay
        modal: true
        width: 420
        padding: 24
        background: Rectangle { radius: Theme.radius; color: Theme.surface
                                border.color: Theme.textMuted; border.width: 1 }
        Column {
            width: parent.width
            spacing: 16
            Text { font.family: Theme.fontFamily; text: "Delete “" + page.selName + "”?"; color: Theme.textPrimary
                   font.pixelSize: Theme.fontBody; font.bold: true
                   width: parent.width; wrapMode: Text.WordWrap }
            Text { font.family: Theme.fontFamily; text: "This permanently removes the project folder and cannot be undone."
                   color: Theme.textSecondary; font.pixelSize: Theme.fontSmall
                   width: parent.width; wrapMode: Text.WordWrap }
            Row {
                spacing: 10
                anchors.right: parent.right
                Button {
                    text: "Cancel"
                    onClicked: deletePopup.close()
                }
                Button {
                    text: "Delete"
                    onClicked: {
                        projectsModel.deleteProject(page.selName)
                        deletePopup.close()
                    }
                    contentItem: Text { font.family: Theme.fontFamily; text: "Delete"; color: "#e06c6c"; font.bold: true
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter }
                }
            }
        }
    }

    // ---- Properties popup (read-only spec sheet) -------------------------
    Popup {
        id: propsPopup
        anchors.centerIn: Overlay.overlay
        modal: true
        width: 460
        padding: 24
        background: Rectangle { radius: Theme.radius; color: Theme.surface
                                border.color: Theme.textMuted; border.width: 1 }
        Column {
            width: parent.width
            spacing: 10
            Text { font.family: Theme.fontFamily; text: "Properties"; color: Theme.textPrimary
                   font.pixelSize: Theme.fontBody; font.bold: true }

            Repeater {
                model: [
                    { k: "Name",          v: page.selProps.name },
                    { k: "Created",       v: page.selProps.created },
                    { k: "Dataset",       v: page.selProps.dataset },
                    { k: "Tokenizer",     v: page.selProps.tokenizer },
                    { k: "Model",         v: page.selProps.model },
                    { k: "Parameters",    v: page.selProps.params },
                    { k: "Hyperparams",   v: page.selProps.hyperparams },
                    { k: "Checkpoints",   v: page.selProps.checkpoints },
                    { k: "Status",        v: page.selProps.status }
                ]
                delegate: Row {
                    required property var modelData
                    width: parent.width
                    Text { font.family: Theme.fontFamily; width: 130; text: modelData.k; color: Theme.textSecondary
                           font.pixelSize: Theme.fontSmall }
                    Text { font.family: Theme.fontFamily; width: parent.width - 130
                           text: (modelData.v !== undefined && modelData.v !== "")
                                 ? modelData.v : "not set yet"
                           color: Theme.textPrimary; font.pixelSize: Theme.fontSmall
                           elide: Text.ElideRight }
                }
            }

            Button {
                anchors.right: parent.right
                text: "Close"
                onClicked: propsPopup.close()
            }
        }
    }
}
