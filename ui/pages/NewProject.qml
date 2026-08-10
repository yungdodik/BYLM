import QtQuick
import QtQuick.Controls.Basic
import ui
import "../components"
import "wizard"

// New Project wizard — one step visible at a time with the vertical StepDots
// progress sidebar on the right. ALL logic lives in newProjectVM (Python); this
// page is a thin view: it swaps a step sub-view via a Loader keyed on
// newProjectVM.currentStepId and drives Back/Next.
Item {
    id: page

    // Set by main.qml when relaunching a half-configured project: resume the
    // wizard at its first incomplete step instead of starting fresh.
    property string resumePath: ""

    // True while the bottom strip is showing a real progress bar. Everything
    // that would otherwise spin hides: a bar that knows the percentage beats a
    // spinner that doesn't, and both at once just looks broken.
    readonly property bool downloading:
        (typeof downloads !== "undefined") && downloads !== null && downloads.active

    Component.onCompleted: {
        if (resumePath.length > 0)
            newProjectVM.resumeProject(resumePath)
        else
            newProjectVM.startNew()
    }

    // Finish -> open the new project's Dashboard.
    // Also rebuild the preview whenever the step changes, so Back/Next and the
    // dot sidebar all land on a populated pane rather than a stale one.
    Connections {
        target: newProjectVM
        function onFinished(path) { appController.openProject(path) }
        function onStepChanged() { newProjectVM.refreshPreview() }
    }

    NavHeader {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: "New Project"
        showHome: true
        onHomeClicked: page.StackView.view.pop(null)   // progress already saved per step
    }

    // Vertical progress sidebar (right) — click a done dot to jump back.
    StepDots {
        id: dots
        count: newProjectVM.stepCount
        currentIndex: newProjectVM.currentStep
        anchors.right: parent.right
        anchors.rightMargin: 40
        anchors.verticalCenter: parent.verticalCenter
        onDotClicked: function(index) { newProjectVM.goToStep(index) }
    }

    // Step label + swappable step body.
    Column {
        id: body
        anchors.top: header.bottom
        anchors.topMargin: 10
        anchors.left: parent.left
        anchors.leftMargin: 60
        anchors.right: dots.left
        anchors.rightMargin: 40
        anchors.bottom: footer.top
        anchors.bottomMargin: 20
        spacing: 14

        Text {
            font.family: Theme.fontFamily
            text: (newProjectVM.currentStep + 1) + ".  "
                  + (newProjectVM.steps[newProjectVM.currentStep] || "")
            color: Theme.textPrimary
            font.pixelSize: Theme.fontTitle
            font.bold: true
        }

        // Steps used to snap in with no transition at all. Each newly loaded
        // step now fades up and slides in slightly, so moving through the
        // wizard reads as one continuous surface instead of a hard cut.
        Loader {
            id: stepLoader
            width: parent.width
            height: body.height - 60
            source: newProjectVM.stepQmlFile(newProjectVM.currentStepId)

            opacity: 0
            transform: Translate { id: slide; y: 0 }
            onLoaded: stepIn.restart()

            ParallelAnimation {
                id: stepIn
                NumberAnimation {
                    target: stepLoader; property: "opacity"
                    from: 0; to: 1
                    duration: Theme.animDuration; easing.type: Easing.OutCubic
                }
                NumberAnimation {
                    target: slide; property: "y"
                    from: 18; to: 0
                    duration: Theme.animDuration; easing.type: Easing.OutCubic
                }
            }
        }
    }

    // Error / status line (above the footer).
    Text {
        font.family: Theme.fontFamily
        anchors.left: parent.left
        anchors.leftMargin: 60
        anchors.bottom: footer.top
        anchors.bottomMargin: 6
        width: dots.left - x - 40
        wrapMode: Text.WordWrap
        // Silent while a download runs: the bottom strip is saying the same
        // thing, with a bar. Errors still win over both.
        text: newProjectVM.error.length > 0 ? ("⚠ " + newProjectVM.error)
              : (newProjectVM.busy && !page.downloading ? newProjectVM.status : "")
        color: newProjectVM.error.length > 0 ? "#e06c6c" : Theme.textMuted
        font.pixelSize: Theme.fontSmall
    }

    // Back (grey) + Next/Finish (accent), bottom-right.
    Row {
        id: footer
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 24
        spacing: 12

        BusyIndicator {
            running: newProjectVM.busy && !page.downloading
            visible: running
            width: 40; height: 40
            anchors.verticalCenter: parent.verticalCenter
        }

        Button {
            id: backBtn
            width: 100; height: 40
            enabled: newProjectVM.currentStep > 0 && !newProjectVM.busy
            text: "Back"
            onClicked: newProjectVM.back()
            background: Rectangle {
                radius: Theme.radius
                color: backBtn.hovered ? Theme.surfaceAlt : Theme.surface
                opacity: backBtn.enabled ? 1.0 : 0.5
                border.color: Theme.textMuted; border.width: 1
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: backBtn.text; color: Theme.textPrimary
                horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            }
        }

        // While bytes are coming down, Next is replaced by Cancel — the wizard
        // can't advance anyway, and this is the only place to stop a download.
        Button {
            id: cancelBtn
            readonly property var dl: (typeof downloads !== "undefined") ? downloads : null
            visible: dl && dl.active
            width: 150; height: 40
            text: dl ? dl.cancelLabel : "Cancel"
            onClicked: dl.cancel()
            background: Rectangle {
                radius: Theme.radius
                color: cancelBtn.hovered ? Theme.surfaceAlt : Theme.surface
                border.color: "#e06c6c"; border.width: 1
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: cancelBtn.text; color: "#e06c6c"; font.bold: true
                horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            }
        }

        Button {
            id: nextBtn
            visible: !cancelBtn.visible
            width: 110; height: 40
            enabled: newProjectVM.canAdvance && !newProjectVM.busy
            text: newProjectVM.isLastStep ? "Finish" : "Next"
            onClicked: newProjectVM.next()
            background: Rectangle {
                radius: Theme.radius
                color: !nextBtn.enabled ? Qt.darker(Theme.accent, 1.6)
                       : (nextBtn.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent)
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: nextBtn.text; color: Theme.onAccent; font.bold: true
                horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            }
        }
    }
}
