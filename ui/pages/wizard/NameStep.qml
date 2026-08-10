import QtQuick
import QtQuick.Controls.Basic
import ui

// Step 1 — project name. Binds to newProjectVM.nameInput. The project folder is
// created when Next is pressed (newProjectVM._next_name -> create_project).
Item {
    id: step

    Column {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.right: parent.right
        spacing: 14

        Text {
            font.family: Theme.fontFamily
            text: "Give your project a name."
            color: Theme.textSecondary
            font.pixelSize: Theme.fontBody
        }

        TextField {
            font.family: Theme.fontFamily
            id: nameField
            width: Math.min(parent.width, 460)
            height: 46
            text: newProjectVM.projectName.length > 0 ? newProjectVM.projectName
                                                       : newProjectVM.nameInput
            enabled: newProjectVM.projectPath.length === 0
            placeholderText: "my_language_model"
            color: Theme.textPrimary
            placeholderTextColor: Theme.textMuted
            font.pixelSize: Theme.fontBody
            selectByMouse: true
            onTextChanged: newProjectVM.nameInput = text
            background: Rectangle {
                radius: Theme.radius
                color: Theme.surface
                border.width: 1
                border.color: nameField.activeFocus ? Theme.accent : Theme.textMuted
            }
        }

        Text {
            font.family: Theme.fontFamily
            width: 460
            wrapMode: Text.WordWrap
            text: newProjectVM.projectPath.length > 0
                  ? ("Created at " + newProjectVM.projectPath)
                  : "Letters, numbers, - and _ only. Must be unique."
            color: newProjectVM.projectPath.length > 0 ? Theme.accent : Theme.textMuted
            font.pixelSize: Theme.fontSmall
        }
    }
}
