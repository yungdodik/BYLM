import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Effects
import ui

// Reusable top bar, rendered as the accent-colored header band the design calls
// for (docx: an orange bar across the top of every screen). Content on the band
// is drawn in Theme.onAccent, which flips between dark and light with the theme:
// an optional Home button (left) that pops the StackView to root, a centered
// title, and an optional settings gear (right).
// Public API (showHome / showSettings / title / homeClicked / settingsClicked)
// is unchanged — pages that used the old dark header keep working as-is.
Item {
    id: root
    height: 56

    property bool showHome: true
    property bool showSettings: false
    property string title: ""

    signal homeClicked()
    signal settingsClicked()

    // The orange band itself.
    Rectangle {
        anchors.fill: parent
        color: Theme.accent
    }

    // Home button (top-left) — dark pill on the orange band.
    Button {
        id: homeBtn
        visible: root.showHome
        anchors.left: parent.left
        anchors.leftMargin: 20
        anchors.verticalCenter: parent.verticalCenter
        width: 96
        height: 36
        text: "← Home"
        onClicked: root.homeClicked()

        // ponytail: transparent on the orange band; hover only tints it.
        background: Rectangle {
            radius: Theme.radius
            color: homeBtn.hovered ? Qt.rgba(0, 0, 0, 0.15) : "transparent"
        }
        contentItem: Text {
            font.family: Theme.fontFamily
            text: homeBtn.text
            color: Theme.onAccent
            font.pixelSize: Theme.fontSmall
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    // Title (centered) — contrasting text on the accent band.
    Text {
        font.family: Theme.fontFamily
        anchors.centerIn: parent
        visible: root.title.length > 0
        text: root.title
        color: Theme.onAccent
        font.pixelSize: Theme.fontTitle
        font.bold: true
    }

    // Settings gear (top-right) — the uploaded (dark) settings icon on orange.
    Button {
        id: gearBtn
        visible: root.showSettings
        anchors.right: parent.right
        anchors.rightMargin: 20
        anchors.verticalCenter: parent.verticalCenter
        width: 40
        height: 40
        onClicked: root.settingsClicked()

        background: Rectangle {
            radius: width / 2
            color: gearBtn.hovered ? Theme.surface : "transparent"
        }
        contentItem: Image {
            source: "../../icons/settings.png"
            fillMode: Image.PreserveAspectFit
            sourceSize.width: 22
            sourceSize.height: 22
            layer.enabled: true
            layer.effect: MultiEffect {
                colorization: 1.0
                colorizationColor: Theme.onAccent
            }
        }
    }
}
