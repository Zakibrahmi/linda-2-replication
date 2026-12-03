"""Render the publication variants of the native Figma figure designs.

Figma source: https://www.figma.com/design/oqYc9pnGvZu3kxUfXbeNub
Local export was necessary because the Figma Starter MCP limit blocked exports.
Requires reportlab and pypdfium2. All drawing remains vector in PDF and SVG.
"""
from pathlib import Path
from html import escape
import base64
import json
import math
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent
for style in ('Regular', 'Medium', 'SemiBold'):
    pdfmetrics.registerFont(TTFont('Plex-' + style, str(ROOT / 'fonts' / f'IBMPlexSans-{style}.ttf')))
C = dict(ink='#182B45', muted='#4C5F74', line='#A4B5C7', pale='#F7F9FC',
         blue='#285B9B', blueBg='#EDF3FC', teal='#096F68', tealBg='#EAF5F2',
         amber='#80510B', amberBg='#FFF5DE', white='#FFFFFF')

class Figure:
    def __init__(self, name, height):
        self.name, self.w, self.h = name, 1600, height
        self.items, self.checks = [], []

    def rect(self, x, y, w, h, bg='white', stroke='line', r=12, sw=1.8):
        self.items.append(dict(kind='rect', x=x, y=y, w=w, h=h,
                               bg=C.get(bg, bg), stroke=C.get(stroke, stroke), r=r, sw=sw))

    def text(self, value, x, y, width, size=26, style='Regular', color='ink'):
        font, lines = 'Plex-' + style, []
        for para in value.split('\n'):
            line = ''
            for word in para.split():
                trial = (line + ' ' + word).strip()
                if line and pdfmetrics.stringWidth(trial, font, size) > width:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
        leading = round(size * 1.23)
        for i, line in enumerate(lines):
            measured = pdfmetrics.stringWidth(line, font, size)
            if measured > width + 0.1:
                raise ValueError(f'Line exceeds width: {self.name}: {line}')
            self.items.append(dict(kind='text', value=line, x=x, y=y + i * leading,
                                   size=size, font=font, style=style, color=C.get(color, color), width=measured))
        return len(lines) * leading

    def stack(self, name, x, y, w, h, contents, bg='white', stroke='line', pad=18, top=17, gap=8):
        self.rect(x, y, w, h, bg, stroke)
        cursor = y + top
        for value, size, style, color in contents:
            cursor += self.text(value, x + pad, cursor, w - 2 * pad, size, style, color) + gap
        used = cursor - gap - y
        self.checks.append(dict(name=name, used=used, available=h-top, fits=used <= h-top+1))
        if used > h - top + 1:
            raise ValueError(f'Card overflow: {name}: {used} > {h-top}')

    def path(self, points, color='muted', dashed=False, arrow_end=True, arrow_start=False, width=2.6):
        self.items.append(dict(kind='path', points=points, color=C.get(color,color),
                               dashed=dashed, end=arrow_end, start=arrow_start, sw=width))

    def render(self):
        scale = 7.16 * 72 / self.w
        c = canvas.Canvas(str(ROOT / (self.name + '.pdf')), pagesize=(self.w * scale, self.h * scale), pageCompression=1)
        c.setTitle('Linda 2.0: ' + self.name.replace('_', ' '))
        c.setAuthor('Yaser Chaaban')
        c.scale(scale, scale)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="{self.h}" viewBox="0 0 1600 {self.h}" xml:space="preserve">',
               '<title>' + escape('Linda 2.0: ' + self.name.replace('_', ' ')) + '</title>',
               '<rect width="100%" height="100%" fill="white"/>',
               '<defs><style>' + ''.join(f'@font-face{{font-family:Plex{style};src:url(data:font/ttf;base64,' + base64.b64encode((ROOT/'fonts'/f'IBMPlexSans-{style}.ttf').read_bytes()).decode('ascii') + ')}' for style in ('Regular','Medium','SemiBold')) + '</style></defs>']
        for it in self.items:
            kind = it['kind']
            if kind == 'rect':
                x,y,w,h = (it[k] for k in ('x','y','w','h'))
                c.setFillColor(HexColor(it['bg'])); c.setStrokeColor(HexColor(it['stroke'])); c.setLineWidth(it['sw'])
                c.roundRect(x, self.h-y-h, w, h, it['r'], fill=1, stroke=1)
                svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{it["r"]}" fill="{it["bg"]}" stroke="{it["stroke"]}" stroke-width="{it["sw"]}"/>')
            elif kind == 'text':
                baseline = it['y'] + it['size'] * 0.98
                c.setFillColor(HexColor(it['color'])); c.setFont(it['font'], it['size'])
                c.drawString(it['x'], self.h-baseline, it['value'])
                svg.append(f'<text x="{it["x"]}" y="{baseline}" font-family="Plex{it["style"]}, IBM Plex Sans, sans-serif" font-size="{it["size"]}" fill="{it["color"]}">{escape(it["value"])}</text>')
            else:
                pts, color = it['points'], it['color']
                c.setStrokeColor(HexColor(color)); c.setLineWidth(it['sw'])
                c.setDash([7,6] if it['dashed'] else [])
                p=c.beginPath();p.moveTo(pts[0][0],self.h-pts[0][1])
                for x,y in pts[1:]:p.lineTo(x,self.h-y)
                c.drawPath(p);c.setDash([])
                path='M '+' L '.join(f'{x} {y}' for x,y in pts)
                dash=' stroke-dasharray="7 6"' if it['dashed'] else ''
                svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{it["sw"]}"{dash}/>')
                for enabled, end, before in [(it['end'],pts[-1],pts[-2]),(it['start'],pts[0],pts[1])]:
                    if not enabled:continue
                    dx,dy=end[0]-before[0],end[1]-before[1];length=math.hypot(dx,dy);ux,uy=dx/length,dy/length
                    tri=[end,(end[0]-ux*11+uy*5.5,end[1]-uy*11-ux*5.5),(end[0]-ux*11-uy*5.5,end[1]-uy*11+ux*5.5)]
                    c.setFillColor(HexColor(color));p=c.beginPath();p.moveTo(tri[0][0],self.h-tri[0][1])
                    for x,y in tri[1:]:p.lineTo(x,self.h-y)
                    p.close();c.drawPath(p,fill=1,stroke=0)
                    svg.append(f'<polygon points="'+ ' '.join(f'{x},{y}' for x,y in tri)+f'" fill="{color}"/>')
        c.showPage();c.save();svg.append('</svg>')
        (ROOT / (self.name+'.svg')).write_text('\n'.join(svg),encoding='utf-8')
        doc=pdfium.PdfDocument(str(ROOT/(self.name+'.pdf')))
        image=doc[0].render(scale=3200/(self.w*scale)).to_pil()
        image.save(ROOT/(self.name+'.png'));doc.close()
        (ROOT/(self.name+'_scene.json')).write_text(json.dumps(dict(width=self.w,height=self.h,items=self.items,layout_checks=self.checks),indent=2),encoding='utf-8')
        return dict(name=self.name,items=len(self.items),cards=self.checks)

a=Figure('architecture',730)
a.rect(275,20,1295,610,'pale','#CBD5E1',16)
a.text('APPLICATIONS',30,32,210,24,'SemiBold','muted')
a.text('COORDINATION AGENT AND LINDA RUNTIME',300,35,750,25,'SemiBold')
a.text('Shared tuples; no peer addressing',1030,35,500,24,'Regular','muted')
a.rect(300,86,1215,62,'white','#CBD5E1',8)
a.text('Trusted schemas, permissions, and waiting policy  |  versions rechecked before commit',318,100,1179,26,'Medium','muted')
for x in (425,720,1350):a.path([(x,148),(x,172)],'line',True)
a.stack('Callers',30,172,210,240,[('REQUESTERS',23,'Medium','muted'),('Agents and\noperator',31,'SemiBold','ink'),('Request and\ncaller key',26,'Regular','ink')])
stages=[(300,250,'01  INTERPRET','LLM agent','Typed request c:\noperation + effect\nconstraints + wait','blue','blueBg'),
        (595,250,'02  VALIDATE','Validate','Schema and units\nPermissions\nEffect consistency','teal','tealBg'),
        (890,250,'03  DISCOVER','Find tuples','Hard constraints\nSemantic ranking\nCandidate IDs','teal','tealBg'),
        (1185,330,'04  RECHECK / EXECUTE','Linda runtime','out: insert a tuple\nrd: copy; preserve\nin: atomic removal','teal','tealBg')]
for x,w,tag,title,body,col,bg in stages:
    a.stack(title,x,172,w,240,[(tag,24,'Medium',col),(title,32,'SemiBold','ink'),(body,26,'Regular','ink')],bg,col)
for x1,x2 in [(240,300),(550,595),(845,890),(1140,1185)]:a.path([(x1,290),(x2,290)])
a.stack('Clarification',300,470,545,110,[('Unresolved or invalid request',28,'SemiBold','amber'),('Clarify or reject; no tuple effect.',26,'Regular','amber')],'amberBg','#D3AF6B')
for x in (425,720):a.path([(x,412),(x,470)],'amber',True)
a.text('out bypasses search',870,421,310,24,'Medium','muted')
a.path([(845,412),(845,458),(1200,458),(1200,412)],'muted',True,width=2)
a.stack('State',890,470,625,110,[('Persistent shared tuple space',28,'SemiBold','ink'),('T: tuples   |   L: ownership   |   R: receipts',26,'Regular','ink')],'white','#7B94AD')
a.path([(1420,412),(1420,470)],'teal',arrow_start=True)
a.text('Runtime rechecks candidates and commits tuple effects and receipts atomically.',300,590,1215,26,'Medium','muted')
a.rect(30,655,1485,62,'tealBg','#7CAFA7',9)
a.text('Typed response: status  |  performed effect  |  tuple ID / version  |  receipt',48,668,1449,28,'Medium','teal')
a.path([(1515,290),(1550,290),(1550,686),(1515,686)],'teal')
a.text('Return',1460,626,100,22,'Medium','teal')

a.path([(135,655),(135,412)],'teal')
a.text('Reply',40,510,90,24,'Medium','teal')

e=Figure('coordination_example',650)
e.text('ILLUSTRATIVE COORDINATION TRACE',30,20,1100,25,'SemiBold','muted')
e.text('One available inspection task',1170,20,400,24,'Regular','muted')
for x,title in [(30,'1  Publish work'),(580,'2  Compete for ownership'),(1130,'3  Read the result')]:e.text(title,x,76,470,32,'SemiBold')
e.stack('Publish',30,132,440,360,[('Monitor agent',29,'SemiBold','blue'),('"Publish an inspection for\npump 03. The motor\ntemperature is rising."',28,'Regular','ink'),('out  →  task t17 is available',27,'Medium','ink'),('The tuple retains the message.',26,'Regular','ink')],'blueBg','blue')
e.stack('Race',580,132,440,360,[('Workers A and B',29,'SemiBold','ink'),('"Claim an overheating task."',27,'Regular','ink'),('Both bind the same version of t17.',27,'Regular','ink'),('A: in commits; owner = A\nB: in returns CONFLICT',27,'Medium','teal'),('t17 is no longer available.',26,'Regular','ink')],'pale','line')
e.stack('Observe',1130,132,440,360,[('Worker A publishes a result',28,'SemiBold','teal'),('out  →  result t18',27,'Medium','ink'),('Reporting agent:\n"Show pump 03\'s result."',27,'Regular','ink'),('rd returns a copy of t18.\nThe result remains available.',27,'Medium','teal')],'tealBg','teal')
for x1,x2 in [(480,570),(1030,1120)]:e.path([(x1,300),(x2,300)])
e.stack('Primitive key',30,516,1540,114,[('out: publish     |     in: remove and assign ownership     |     rd: copy and preserve availability',29,'Medium','ink'),('Example values only; this trace is not a measured experimental result.',25,'Regular','muted')])
m = Figure('linda_motivation', 640)
m.stack('Shared task', 30, 22, 1540, 116, [
    ('ONE AVAILABLE TUPLE', 25, 'SemiBold', 'muted'),
    ('("inspection", "pump-03", "rising motor temperature")', 33, 'Medium', 'ink'),
], 'pale')
for x, title, color in [(30, 'Classical Linda', 'blue'), (820, 'Linda 2.0', 'teal')]:
    m.text(title, x, 163, 750, 36, 'SemiBold', color)
m.stack('Caller writes a pattern', 30, 223, 750, 224, [
    ('Caller supplies the operation and pattern', 29, 'SemiBold', 'blue'),
    ('in("inspection", "pump-03", ?description)', 30, 'Medium', 'ink'),
    ('The caller already knows the tuple fields and pump ID.', 28, 'Regular', 'ink'),
], 'blueBg', 'blue', gap=18)
m.stack('Caller describes intent', 820, 223, 750, 224, [
    ('Caller describes the intended work', 29, 'SemiBold', 'teal'),
    ('“I’ll handle the pump that’s running hot. Keep it for me.”', 30, 'Medium', 'ink'),
    ('LLM infers acquisition and resolves the description to pump-03.', 28, 'Regular', 'ink'),
], 'tealBg', 'teal', gap=6)
for x, color in [(405, 'blue'), (1195, 'teal')]:
    m.path([(x, 452), (x, 490)], color)
m.stack('Common outcome', 30, 493, 1540, 117, [
    ('SAME TUPLE EFFECT', 25, 'SemiBold', 'muted'),
    ('Linda executes in atomically. The inspection tuple leaves the available space.', 31, 'Medium', 'ink'),
], 'pale')
if __name__=='__main__':
    import sys
    chosen = {'--motivation-only': [m], '--architecture-only': [a], '--example-only': [e]}
    selected = chosen.get(sys.argv[1] if len(sys.argv) > 1 else None, [a, e, m])
    print(json.dumps([figure.render() for figure in selected], indent=2))
