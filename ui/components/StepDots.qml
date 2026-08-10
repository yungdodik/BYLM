import QtQuick
import ui

// Vertical column of N dots — the wizard progress sidebar.
// accent = done or current step, locked grey (#666) = not yet reachable.
// Dots up to (and including) currentIndex are clickable for back navigation.
Column {
    id: root
    spacing: 18

    property int count: 6
    property int currentIndex: 0   // 0-based; dots <= currentIndex are "done/current"

    signal dotClicked(int index)

    Repeater {
        model: root.count
        delegate: Rectangle {
            required property int index
            width: 16
            height: 16
            radius: 8
            color: index <= root.currentIndex ? Theme.accent : Theme.locked

            Behavior on color {
                ColorAnimation { duration: Theme.animDuration }
            }

            MouseArea {
                anchors.fill: parent
                anchors.margins: -6            // easier click target
                enabled: parent.index <= root.currentIndex
                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                onClicked: root.dotClicked(parent.index)
            }
        }
    }
}
