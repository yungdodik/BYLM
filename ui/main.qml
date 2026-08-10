import QtQuick
import QtQuick.Controls.Basic
import ui
import "pages"

// Root window. Hosts a single StackView (card stack). initialItem = Home.
// Pages navigate via the StackView.view attached property:
//   push a sibling page  -> StackView.view.push("Other.qml")
//   return to Home        -> StackView.view.pop(null)
ApplicationWindow {
    id: window
    width: 1200
    height: 800
    visible: true
    title: "BYLM"
    color: Theme.background
    // Ambient font for every Control that doesn't override its contentItem
    // (SpinBox, default-style ComboBox/TextField). Qt Quick Controls propagate
    // `font` down the visual tree; plain Text/custom contentItem Text do NOT,
    // so those are bound to Theme.fontFamily individually instead.
    font.family: Theme.fontFamily

    // When Python asks to open a project (wizard Finish / My Projects launch),
    // push the Dashboard with the project's path. Nav lives here in QML.
    Connections {
        target: appController
        function onOpenProjectRequested(path) {
            stack.push("pages/Dashboard.qml", { "projectPath": path })
        }
        // A half-configured project resumes in the wizard at its first
        // incomplete step (resumePath tells NewProject.qml to resume, not start).
        function onResumeProjectRequested(path) {
            stack.push("pages/NewProject.qml", { "resumePath": path })
        }
    }

    StackView {
        id: stack
        anchors.fill: parent
        initialItem: Home {}

        // Smooth slide transitions on push/pop. Both pages move as one filmstrip:
        // the entering and exiting pages slide the same direction at the same
        // rate, so their edges stay glued together. CRUCIAL: all four use the
        // SAME easing. With mismatched curves (OutCubic enter / InCubic exit) the
        // incoming page raced ahead on its fast-start curve while the outgoing
        // one lagged — which is why Home appeared fully formed before the wizard
        // had slid away. One shared InOutCubic keeps them locked in step.
        pushEnter: Transition {
            NumberAnimation {
                property: "x"; from: window.width; to: 0
                duration: Theme.animDuration; easing.type: Easing.InOutCubic
            }
        }
        pushExit: Transition {
            NumberAnimation {
                property: "x"; from: 0; to: -window.width
                duration: Theme.animDuration; easing.type: Easing.InOutCubic
            }
        }
        popEnter: Transition {
            NumberAnimation {
                property: "x"; from: -window.width; to: 0
                duration: Theme.animDuration; easing.type: Easing.InOutCubic
            }
        }
        popExit: Transition {
            NumberAnimation {
                property: "x"; from: 0; to: window.width
                duration: Theme.animDuration; easing.type: Easing.InOutCubic
            }
        }
    }

    // Global download strip: a hairline glued to the very bottom edge, on top of
    // whatever page is showing, with the percentage + ETA in the bottom-right
    // corner. Fed by DownloadBus (ui/bridge/download_bus.py), which sees every
    // download in the app, so nothing per-page has to opt in.
    // `dl` is null in headless QML checks, where context properties aren't set.
    Item {
        readonly property var dl: (typeof downloads !== "undefined") ? downloads : null

        anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
        height: 3
        z: 100
        opacity: (dl && dl.active) ? 1 : 0
        visible: opacity > 0
        Behavior on opacity { NumberAnimation { duration: Theme.animDuration } }

        Rectangle { anchors.fill: parent; color: Theme.surfaceAlt }

        Rectangle {
            height: parent.height
            width: parent.width * (parent.dl ? parent.dl.progress : 0)
            color: Theme.accent
            Behavior on width { NumberAnimation { duration: 180 } }
        }

        Text {
            anchors.left: parent.left
            anchors.leftMargin: 14
            anchors.bottom: parent.top
            anchors.bottomMargin: 6
            text: parent.dl ? parent.dl.label : ""
            color: Theme.textSecondary
            font.family: Theme.fontFamily
            font.pixelSize: Theme.fontSmall
        }
    }
}
