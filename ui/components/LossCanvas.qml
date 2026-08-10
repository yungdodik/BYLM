import QtQuick
import ui

// LossCanvas — themed live loss chart. Draws the training-loss line (accent,
// with a shaded area beneath), the validation-loss line (a second color), a
// simple y-axis grid, and a perplexity readout. Ports the scaling/axis math
// from ui/widgets/loss_curve.py (QPainter) into a QML Canvas.
//
// Data comes from TrainingVM: bind `train` and `val` to point arrays whose
// elements are {"x": <step>, "y": <loss>}. Repaints whenever they change.
Rectangle {
    id: root
    color: Theme.surface
    radius: Theme.radius
    border.color: Theme.surfaceAlt
    border.width: 1

    // Point arrays: [{ x, y }, ...]
    property var train: []
    property var val: []
    property real perplexity: 0.0

    // Redraw when the series change.
    onTrainChanged: canvas.requestPaint()
    onValChanged: canvas.requestPaint()

    // Padding around the plot area (mirrors loss_curve.py PAD_*).
    // padT leaves room for the chart title drawn above the plot — without it
    // the chart was unlabelled and read as ambiguous (loss? perplexity?).
    readonly property int padL: 52
    readonly property int padT: 38
    readonly property int padR: 16
    readonly property int padB: 30

    Canvas {
        id: canvas
        anchors.fill: parent
        anchors.margins: 8

        onPaint: {
            var ctx = getContext("2d");
            ctx.reset();
            var w = width, h = height;
            var plotX = root.padL, plotY = root.padT;
            var plotW = w - root.padL - root.padR;
            var plotH = h - root.padT - root.padB;
            if (plotW <= 0 || plotH <= 0)
                return;

            // Chart title — states outright WHAT is plotted. The y values are
            // cross-entropy loss; perplexity is only a derived readout.
            ctx.fillStyle = Theme.textPrimary;
            ctx.font = "bold 13px sans-serif";
            ctx.textAlign = "left";
            ctx.textBaseline = "alphabetic";
            ctx.fillText("Training loss", plotX - 40, 18);
            ctx.fillStyle = Theme.textMuted;
            ctx.font = "11px sans-serif";
            ctx.fillText("cross-entropy per token · lower is better",
                         plotX - 40 + 86, 18);

            // Plot border
            ctx.strokeStyle = Qt.rgba(1, 1, 1, 0.12);
            ctx.lineWidth = 1;
            ctx.strokeRect(plotX, plotY, plotW, plotH);

            // ponytail: no y-axis "loss" caption — the two-line title above
            // already says the axis is loss, so it was pure clutter.

            var tr = root.train || [];
            var vl = root.val || [];
            var all = tr.concat(vl);
            if (all.length === 0) {
                ctx.fillStyle = Theme.textMuted;
                ctx.font = "13px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("Waiting for first training step…",
                             plotX + plotW / 2, plotY + plotH / 2);
                return;
            }

            // --- axis ranges (ported from loss_curve.py) ---
            var xMin = all[0].x, xMax = all[0].x;
            var yLo = all[0].y, yHi = all[0].y;
            for (var i = 0; i < all.length; i++) {
                if (all[i].x < xMin) xMin = all[i].x;
                if (all[i].x > xMax) xMax = all[i].x;
                if (all[i].y < yLo) yLo = all[i].y;
                if (all[i].y > yHi) yHi = all[i].y;
            }
            var yMin = Math.max(0.0, yLo * 0.92);
            var yMax = yHi * 1.08 + 1e-9;
            var xRange = Math.max(xMax - xMin, 1);
            var yRange = Math.max(yMax - yMin, 1e-9);

            function sx(x) { return plotX + ((x - xMin) / xRange) * plotW; }
            function sy(y) { return plotY + plotH - ((y - yMin) / yRange) * plotH; }

            // --- y grid + labels ---
            ctx.font = "10px sans-serif";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            var nTicks = 4;
            for (var t = 0; t <= nTicks; t++) {
                var frac = t / nTicks;
                var yVal = yMin + frac * yRange;
                var py = plotY + plotH - frac * plotH;
                ctx.strokeStyle = Qt.rgba(1, 1, 1, 0.06);
                ctx.beginPath();
                ctx.moveTo(plotX, py);
                ctx.lineTo(plotX + plotW, py);
                ctx.stroke();
                ctx.fillStyle = Theme.textMuted;
                ctx.fillText(yVal.toFixed(2), plotX - 6, py);
            }

            // --- shaded area under the train line ---
            if (tr.length >= 1) {
                ctx.beginPath();
                ctx.moveTo(sx(tr[0].x), plotY + plotH);
                for (var a = 0; a < tr.length; a++)
                    ctx.lineTo(sx(tr[a].x), sy(tr[a].y));
                ctx.lineTo(sx(tr[tr.length - 1].x), plotY + plotH);
                ctx.closePath();
                ctx.fillStyle = Qt.rgba(Theme.accent.r, Theme.accent.g,
                                        Theme.accent.b, 0.14);
                ctx.fill();
            }

            // --- train line (accent) ---
            drawSeries(ctx, tr, Theme.accent, false, sx, sy, plotY, plotH);
            // --- val line (second color) ---
            drawSeries(ctx, vl, root.valColor, true, sx, sy, plotY, plotH);

            // --- legend ---
            var lx = plotX + plotW - 96, ly = plotY + 12;
            ctx.textAlign = "left";
            ctx.lineWidth = 2;
            ctx.strokeStyle = Theme.accent;
            ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 16, ly); ctx.stroke();
            ctx.fillStyle = Theme.textSecondary;
            ctx.fillText("Train", lx + 22, ly);
            if (vl.length > 0) {
                ly += 15;
                ctx.strokeStyle = root.valColor;
                ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 16, ly); ctx.stroke();
                ctx.fillStyle = Theme.textSecondary;
                ctx.fillText("Val", lx + 22, ly);
            }

            // --- x-axis label ---
            ctx.fillStyle = Theme.textMuted;
            ctx.textAlign = "center";
            ctx.fillText("Training steps", plotX + plotW / 2, h - root.padB / 2);
        }

        // Draw one series as a poly-line, dashed for val, with a dot on the last point.
        function drawSeries(ctx, pts, color, dashed, sx, sy, plotY, plotH) {
            if (!pts || pts.length === 0)
                return;
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            if (dashed) ctx.setLineDash([6, 4]); else ctx.setLineDash([]);
            if (pts.length === 1) {
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.arc(sx(pts[0].x), sy(pts[0].y), 3, 0, 2 * Math.PI);
                ctx.fill();
            } else {
                ctx.beginPath();
                ctx.moveTo(sx(pts[0].x), sy(pts[0].y));
                for (var i = 1; i < pts.length; i++)
                    ctx.lineTo(sx(pts[i].x), sy(pts[i].y));
                ctx.stroke();
            }
            ctx.setLineDash([]);
            // Highlight last point
            var last = pts[pts.length - 1];
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(sx(last.x), sy(last.y), 3, 0, 2 * Math.PI);
            ctx.fill();
        }
    }

    // Second series color (val). Not in Theme's token set, kept local + themed.
    readonly property color valColor: Theme.accentAlt

    // Perplexity readout — top-RIGHT, away from the title, and named as a
    // derived number so it cannot be mistaken for what the curve plots.
    Text {
        font.family: Theme.fontFamily
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 14
        visible: root.perplexity > 0
        text: "Perplexity (e^loss): " + (isFinite(root.perplexity)
              ? root.perplexity.toFixed(2) : "∞")
        color: Theme.accent
        font.pixelSize: Theme.fontSmall
        font.bold: true
    }
}
