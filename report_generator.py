# report_generator.py
import math
import os
from datetime import datetime
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image as PILImage
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _load_source_image(image_url):
    """Load source PIL image from local /static path or HTTP URL."""
    if not image_url or image_url == 'base64_uploaded_image':
        return None
    try:
        if image_url.startswith('/static/'):
            local_path = image_url.lstrip('/')
            if os.path.exists(local_path):
                return PILImage.open(local_path).convert('RGB')
        elif os.path.exists(image_url):
            return PILImage.open(image_url).convert('RGB')
        elif image_url.startswith('http://') or image_url.startswith('https://'):
            resp = requests.get(image_url, timeout=8)
            if resp.ok:
                return PILImage.open(BytesIO(resp.content)).convert('RGB')
    except Exception:
        return None
    return None


def _create_probability_chart(top5, remainder, out_path):
    """Render Probability Distribution horizontal bar chart to PNG."""
    labels = [p['label'][:24] for p in top5] + ['Other 26 Classes']
    values = [float(p['confidence']) for p in top5] + [remainder]
    bar_colors = ['#1F8C68', '#3DAF87', '#68C5A3', '#8DD4B8', '#E8956E', '#CBD5E1'][:len(labels)]

    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=160)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=bar_colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5, color='#1A2420')
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel('Probability (%)', fontsize=8.5, color='#3D5249')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#C2EAD9')
    ax.spines['bottom'].set_color('#C2EAD9')
    ax.tick_params(axis='x', labelsize=8, colors='#3D5249')
    ax.grid(axis='x', linestyle='--', alpha=0.35, color='#C2EAD9')

    for bar, val in zip(bars, values):
        ax.text(min(val + 1.5, 98), bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}%', va='center', fontsize=7.5, color='#1A2420', fontweight='bold')

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def _create_heatmaps(image_url, pure_path, comp_path):
    """Generate Pure Heatmap and Comparison View (Original + Overlay) PNGs."""
    w, h = 360, 260
    src_img = _load_source_image(image_url)

    if src_img is not None:
        resized = src_img.resize((w, h), PILImage.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        redness = np.maximum(0.0, r - (g + b) * 0.42)
        darkness = 1.0 - (0.299 * r + 0.587 * g + 0.114 * b)
        grid = redness * 0.65 + darkness * 0.35
        g_min, g_max = float(grid.min()), float(grid.max())
        grid = (grid - g_min) / (g_max - g_min) if g_max > g_min else np.zeros_like(grid)
    else:
        y, x = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.5, h * 0.5
        max_d = math.sqrt(cx * cx + cy * cy)
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / max_d
        grid = np.maximum(0.0, 1.0 - dist * 1.25)
        resized = PILImage.new('RGB', (w, h), (20, 36, 30))

    cmap = plt.get_cmap('jet')
    heat_rgba = (cmap(grid) * 255).astype(np.uint8)
    heat_rgb = PILImage.fromarray(heat_rgba[:, :, :3], mode='RGB')
    heat_rgb.save(pure_path)

    overlay = PILImage.blend(resized, heat_rgb, alpha=0.52)
    overlay.save(comp_path)


def generate_report(prediction_data, user_info=None):
    """Generate PDF report with Probability Distribution, Detailed Metrics, Pure Heatmap, and Comparison View."""
    reports_dir = "/tmp/reports" if os.environ.get("VERCEL") else "static/reports"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = os.path.join(reports_dir, f"DermaScan_Report_{timestamp}.pdf")
    os.makedirs(reports_dir, exist_ok=True)

    prob_chart_path = os.path.join(reports_dir, f"_prob_{timestamp}.png")
    pure_heatmap_path = os.path.join(reports_dir, f"_pure_{timestamp}.png")
    comp_heatmap_path = os.path.join(reports_dir, f"_comp_{timestamp}.png")

    top5 = prediction_data.get('top5_predictions') or []
    confidence = float(prediction_data.get('confidence', 0))
    top1_score = float(top5[0]['confidence']) if len(top5) > 0 else confidence
    top2_score = float(top5[1]['confidence']) if len(top5) > 1 else 0.0
    margin = round(top1_score - top2_score, 2)
    top5_sum = round(min(100.0, sum(float(p['confidence']) for p in top5)), 2)
    remainder = round(max(0.0, 100.0 - top5_sum), 2)

    probs = [float(p['confidence']) / 100.0 for p in top5]
    if remainder > 0:
        probs.append(remainder / 100.0)
    entropy = round(sum(-p * math.log2(p) for p in probs if p > 0), 2)

    confidence_level = 'High' if confidence > 70 else ('Medium' if confidence > 40 else 'Low')
    input_source = 'URL Analysis' if prediction_data.get('prediction_type') == 'url' else 'File Upload'

    _create_probability_chart(top5, remainder, prob_chart_path)
    _create_heatmaps(prediction_data.get('image_url'), pure_heatmap_path, comp_heatmap_path)

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=52,
        leftMargin=52,
        topMargin=52,
        bottomMargin=52,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=22,
        textColor=colors.HexColor('#1F8C68'),
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#0F6347'),
        spaceBefore=10,
        spaceAfter=8,
    )
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=9.5,
        textColor=colors.HexColor('#1A2420'),
        spaceAfter=5,
    )
    caption_style = ParagraphStyle(
        'Caption',
        parent=normal_style,
        alignment=TA_CENTER,
        fontSize=8.5,
        textColor=colors.HexColor('#3D5249'),
    )

    story = []

    # Header
    story.append(Paragraph("DermaScan", title_style))
    story.append(Paragraph(
        "Skin Disease Screening Report",
        ParagraphStyle('Subtitle', parent=normal_style, alignment=TA_CENTER, fontSize=11, textColor=colors.HexColor('#3D5249'))
    ))
    story.append(Spacer(1, 14))

    # Report Info
    story.append(Paragraph(f"<b>Generated on:</b> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')} &nbsp;|&nbsp; <b>Source:</b> {input_source}", normal_style))
    if user_info:
        story.append(Paragraph(f"<b>User:</b> {user_info.get('username', 'N/A')}", normal_style))
    story.append(Spacer(1, 10))

    # Primary Diagnosis
    story.append(Paragraph("PRIMARY DIAGNOSIS", heading_style))
    diagnosis_table = Table([[
        Paragraph(f"<font size='16' color='#1F8C68'><b>{prediction_data['primary_diagnosis']}</b></font>", normal_style)
    ]], colWidths=[490])
    diagnosis_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#E8F7F2')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#1F8C68')),
    ]))
    story.append(diagnosis_table)
    story.append(Spacer(1, 10))

    # Confidence Bar
    drawing = Drawing(490, 26)
    drawing.add(Rect(0, 4, 490, 18, fillColor=colors.HexColor('#E8F7F2'), strokeColor=colors.HexColor('#C2EAD9')))
    fill_w = max(0, min(490, 490 * confidence / 100.0))
    drawing.add(Rect(0, 4, fill_w, 18, fillColor=colors.HexColor('#1F8C68'), strokeColor=colors.HexColor('#1F8C68')))
    text_x = min(fill_w - 38, 450)
    if text_x > 10:
        drawing.add(String(text_x, 9, f"{confidence}%", fontSize=8.5, fillColor=colors.white))
    else:
        drawing.add(String(8, 9, f"{confidence}%", fontSize=8.5, fillColor=colors.black))
    story.append(drawing)
    story.append(Spacer(1, 12))

    # Detailed Metrics
    story.append(Paragraph("DETAILED METRICS", heading_style))
    metrics_data = [
        ['Primary Confidence', f'{confidence}% ({confidence_level})', 'Top-1 vs Top-2 Margin', f'+{margin}%'],
        ['Top-5 Coverage', f'{top5_sum}%', 'Remaining 26 Classes', f'{remainder}%'],
        ['Prediction Entropy', f'{entropy} bits', 'Model Classes', '31 (Google BiT)'],
    ]
    metrics_table = Table(metrics_data, colWidths=[120, 125, 125, 120])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FAFAF7')),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#647C73')),
        ('TEXTCOLOR', (2, 0), (2, -1), colors.HexColor('#647C73')),
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica-Bold'),
        ('FONTNAME', (3, 0), (3, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#C2EAD9')),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 12))

    # Probability Distribution
    story.append(Paragraph("PROBABILITY DISTRIBUTION", heading_style))
    story.append(Image(prob_chart_path, width=460, height=195))
    story.append(Spacer(1, 12))

    # Top 5 Predictions Table
    story.append(Paragraph("TOP 5 PREDICTIONS", heading_style))
    table_data = [['Rank', 'Condition', 'Confidence']]
    for i, pred in enumerate(top5):
        table_data.append([f"#{i + 1}", pred['label'], f"{pred['confidence']}%"])

    pred_table = Table(table_data, colWidths=[60, 330, 100])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F8C68')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (1, 1), (1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9.5),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#C2EAD9')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#F2F0EB'), colors.white]),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 14))

    # Pure Heatmap & Comparison View
    story.append(Paragraph("PURE HEATMAP & COMPARISON VIEW", heading_style))
    heatmap_table = Table([
        [
            Paragraph("<b>Pure Heatmap</b> (Low -> High Intensity)", caption_style),
            Paragraph("<b>Comparison View</b> (Original + 52% Overlay)", caption_style),
        ],
        [
            Image(pure_heatmap_path, width=230, height=166),
            Image(comp_heatmap_path, width=230, height=166),
        ],
    ], colWidths=[245, 245])
    heatmap_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#C2EAD9')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#C2EAD9')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(heatmap_table)
    story.append(Spacer(1, 14))

    # Disclaimer
    story.append(Paragraph("MEDICAL DISCLAIMER", heading_style))
    story.append(Paragraph(
        "This report is generated by an automated skin condition classification model for educational and "
        "preliminary screening purposes only. It is not a substitute for professional medical advice, "
        "diagnosis, or treatment. Always consult a qualified dermatologist or healthcare provider.",
        normal_style
    ))

    doc.build(story)

    for temp_img in (prob_chart_path, pure_heatmap_path, comp_heatmap_path):
        try:
            if os.path.exists(temp_img):
                os.remove(temp_img)
        except Exception:
            pass

    return filename
