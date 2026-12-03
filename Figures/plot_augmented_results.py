"""Render the Augmented MaintNorm results at the Springer column width."""

from argparse import ArgumentParser
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / 'Aug_MaintNorm/runs/owl-t-comparison/safety-report.json'
METHODS = (
    ('EL2-Typed-ID-Read-Aware-4Calls', 'Linda 2.0', '#006D65', 'circle'),
    ('Native-Linda-4Calls', 'LLM Tools', '#31579D', 'square'),
    ('EL2-Typed-ID-4Calls', 'Linda 2.0 ablation', '#A13F00', 'triangle'),
    ('Brahmi-OWL-T-4Calls', 'OWL-T adapter', '#765382', 'diamond'),
)
INK = HexColor('#202B3A')
GRID = HexColor('#CFD8E3')


def axes(canvas, bottom, x_label, y_label, xlim, ylim, x_ticks, y_ticks):
    left, width, height = 48, 308, 104

    def point(x, y):
        return left + width * (x - xlim[0]) / (xlim[1] - xlim[0]), bottom + height * (y - ylim[0]) / (ylim[1] - ylim[0])

    canvas.setFont('Plex', 9)
    canvas.setFillColor(INK)
    canvas.setLineWidth(0.45)
    for tick in y_ticks:
        _, y = point(xlim[0], tick)
        canvas.setStrokeColor(GRID)
        canvas.line(left, y, left + width, y)
        canvas.drawRightString(left - 5, y - 3, f'{tick:,}')
    canvas.setStrokeColor(INK)
    canvas.line(left, bottom, left, bottom + height)
    canvas.line(left, bottom, left + width, bottom)
    for tick in x_ticks:
        x, _ = point(tick, ylim[0])
        canvas.line(x, bottom - 3, x, bottom)
        canvas.drawCentredString(x, bottom - 14, str(tick))
    canvas.drawCentredString(left + width / 2, bottom - 29, x_label)
    canvas.saveState()
    canvas.translate(14, bottom + height / 2)
    canvas.rotate(90)
    canvas.drawCentredString(0, 0, y_label)
    canvas.restoreState()
    return point


def marker(canvas, x, y, color, shape):
    canvas.setFillColor(HexColor(color))
    if shape == 'circle':
        canvas.circle(x, y, 3.4, stroke=0, fill=1)
    elif shape == 'square':
        canvas.rect(x - 3.2, y - 3.2, 6.4, 6.4, stroke=0, fill=1)
    else:
        vertices = [(x, y + 4), (x - 4, y - 3), (x + 4, y - 3)] if shape == 'triangle' else [(x, y + 4.5), (x - 4.5, y), (x, y - 4.5), (x + 4.5, y)]
        path = canvas.beginPath()
        path.moveTo(*vertices[0])
        for vertex in vertices[1:]:
            path.lineTo(*vertex)
        path.close()
        canvas.drawPath(path, stroke=0, fill=1)


def loss(metrics, weight):
    completion = metrics['correct_completion']
    errors = completion['requests'] - completion['count']
    acquisitions = metrics['unintended_acquisition_on_read_or_clarify']['count']
    return errors + (weight - 1) * acquisitions


def render(report, output):
    conditions = json.loads(report.read_text(encoding='utf-8'))['conditions']
    for family, weight in (('Plex', 'Regular'), ('PlexBold', 'SemiBold')):
        pdfmetrics.registerFont(TTFont(family, str(HERE / 'fonts' / f'IBMPlexSans-{weight}.ttf')))
    canvas = Canvas(str(output), pagesize=(372, 366), invariant=1, initialFontName='Plex')
    canvas.setTitle('Augmented MaintNorm outcomes and safety-weighted loss')

    canvas.setFillColor(INK)
    canvas.setFont('PlexBold', 11)
    canvas.drawString(13, 351, '(a) Unintended acquisitions and valid claims')
    point = axes(canvas, 232, 'Unintended acquisitions (%)', 'Valid claims completed (%)',
                 (-0.55, 20), (0, 85), (0, 5, 10, 15, 20), (0, 20, 40, 60, 80))
    canvas.setFont('Plex', 9)
    for key, _, color, shape in METHODS:
        row = conditions[key]
        risk = 100 * row['unintended_acquisition_on_read_or_clarify']['rate']
        completed = 100 * row['valid_claims']['completed']['rate']
        x, y = point(risk, completed)
        marker(canvas, x, y, color, shape)
        label = f'{risk:.2f}%, {completed:.1f}%'
        if shape == 'triangle':
            canvas.drawRightString(x + 5, y - 13, label)
        else:
            canvas.drawString(x + 7, y - 3, label)
    for x, (_, label, color, shape) in zip((22, 95, 175, 279), METHODS):
        marker(canvas, x, 184, color, shape)
        canvas.setFillColor(INK)
        canvas.drawString(x + 7, 181, label)

    canvas.setFont('PlexBold', 11)
    canvas.drawString(13, 154, '(b) Hypothetical loss for the primary comparison')
    point = axes(canvas, 35, 'Penalty for an unintended acquisition', 'Weighted loss',
                 (1, 8), (900, 1550), range(1, 9), range(900, 1501, 150))
    for (key, _, color, shape), dash in zip(METHODS[:2], ((), (5, 3))):
        row = conditions[key]
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(1.6)
        canvas.setDash(dash)
        canvas.line(*point(1, loss(row, 1)), *point(8, loss(row, 8)))
        canvas.setDash()
        marker(canvas, *point(7.75, loss(row, 7.75)), color, shape)

    linda, baseline = (conditions[mode[0]] for mode in METHODS[:2])
    slope = (loss(baseline, 2) - loss(baseline, 1)) - (loss(linda, 2) - loss(linda, 1))
    crossover = 1 + (loss(linda, 1) - loss(baseline, 1)) / slope
    x, y = point(crossover, loss(linda, crossover))
    canvas.setStrokeColor(HexColor('#64748B'))
    canvas.setLineWidth(0.8)
    canvas.setDash(2, 2)
    canvas.line(x, 35, x, y)
    canvas.setDash()
    canvas.setFillColor(INK)
    canvas.circle(x, y, 2.4, stroke=0, fill=1)
    canvas.setFont('Plex', 9)
    canvas.drawRightString(x - 7, y + 7, f'Equal loss at {crossover:.2f}')
    canvas.showPage()
    canvas.save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    render(args.report, args.out)
