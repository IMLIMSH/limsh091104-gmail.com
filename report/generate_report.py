import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, ListFlowable, ListItem
)
from reportlab.platypus.flowables import KeepTogether
from PIL import Image as PILImage

REPO = r"C:\Users\limsh\Downloads\byte2beat_handoff\byte2beat"
OUT = os.path.join(REPO, "report", "Byte2Beat_Summary_Report.pdf")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

styles = getSampleStyleSheet()
title_style = ParagraphStyle('TitleX', parent=styles['Title'], fontSize=20, leading=24, spaceAfter=4)
subtitle_style = ParagraphStyle('SubtitleX', parent=styles['Normal'], fontSize=13, leading=16,
                                 textColor=colors.HexColor('#444444'), spaceAfter=10)
meta_style = ParagraphStyle('MetaX', parent=styles['Normal'], fontSize=10, leading=13, spaceAfter=4)
h1_style = ParagraphStyle('H1X', parent=styles['Heading1'], fontSize=13.5, spaceBefore=9, spaceAfter=4,
                           textColor=colors.HexColor('#1F3864'))
h2_style = ParagraphStyle('H2X', parent=styles['Heading2'], fontSize=11, spaceBefore=5, spaceAfter=3,
                           textColor=colors.HexColor('#2E4C7E'))
body_style = ParagraphStyle('BodyX', parent=styles['Normal'], fontSize=9.3, leading=12.4, spaceAfter=6,
                             alignment=TA_LEFT)
caption_style = ParagraphStyle('CaptionX', parent=styles['Normal'], fontSize=8, leading=10,
                                alignment=TA_CENTER, textColor=colors.HexColor('#555555'), spaceAfter=6)
bullet_style = ParagraphStyle('BulletX', parent=body_style, spaceAfter=2)
ref_style = ParagraphStyle('RefX', parent=body_style, fontSize=8.7, leading=11.5, spaceAfter=4)

story = []
story.append(Paragraph('Byte2Beat: The Trust Gap', title_style))
story.append(Paragraph('Measured vs. Self-Reported Risk Factors in Cardiovascular Disease Risk Reclassification', subtitle_style))
story.append(Paragraph('<i>Hack4Health "Byte 2 Beat" Hackathon &mdash; Summary Report</i>', meta_style))
story.append(Paragraph('<b>Team:</b> KMU_ABM23_LMP &nbsp;&nbsp;&nbsp; <b>Members:</b> IMLIMSH, GM0205, winning_ticket', meta_style))
story.append(Spacer(1, 6))

def bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(t, bullet_style), leftIndent=12) for t in items],
        bulletType='bullet', start='\u2022', leftIndent=14, spaceBefore=1, spaceAfter=4,
    )

def refs(items):
    return ListFlowable(
        [ListItem(Paragraph(t, ref_style), leftIndent=14) for t in items],
        bulletType='1', leftIndent=16, spaceBefore=1, spaceAfter=3,
    )

# 1. Problem framing
story.append(Paragraph('1. Problem Framing', h1_style))
story.append(Paragraph(
    'Cardiovascular disease (CVD) risk calculators widely combine objectively measured clinical '
    'variables (blood pressure, cholesterol, glucose, BMI) with patient self-reported lifestyle '
    'behaviors (smoking status, alcohol use, physical activity). Self-reported behavioral data is '
    'cheap to collect and clinically intuitive, but is also known to be subject to recall bias and '
    'social-desirability bias, raising the question of how much clinical value it actually adds once '
    'objective measurements are already available.', body_style))
story.append(Paragraph(
    'This "trust gap" between measured and self-reported inputs matters practically: many public '
    'health screening tools and mobile risk calculators rely heavily on self-report because objective '
    'measurement is unavailable, so understanding whether self-reported data meaningfully changes who '
    'gets flagged as high risk is directly relevant to how much confidence such tools deserve.', body_style))
story.append(Paragraph(
    'We frame this as a net reclassification question rather than a pure accuracy question: does '
    'adding self-reported lifestyle variables to an already-measured-factor model change which patients '
    'cross a clinically meaningful risk-tier boundary, and if so, is that change large enough to be '
    'statistically distinguishable from noise?', body_style))

# 2. Methods
story.append(Paragraph('2. Methods and Evaluation', h1_style))
story.append(Paragraph('Dataset', h2_style))
story.append(Paragraph(
    '70,000-patient cardiovascular examination dataset provided by Hack4Health via the competition '
    'resource drive (record structure matches the public Kaggle "Cardiovascular Disease dataset", '
    'sulianova). After removing physiologically implausible records (ap_hi/ap_lo range and consistency '
    'checks, height in [140,210]cm, weight in [40,180]kg), 68,513 records (97.88%) remained.', body_style))
story.append(Paragraph('Models', h2_style))
story.append(Paragraph(
    'Two logistic regression classifiers were fit on a fixed, stratified 75/25 train/test split '
    '(random_state=42):', body_style))
story.append(bullets([
    '<b>Model A (measured):</b> age, systolic/diastolic blood pressure, cholesterol, glucose, BMI, '
    'and gender (a fixed demographic control present in both models).',
    '<b>Model B (measured + self-report):</b> Model A plus three self-reported lifestyle variables '
    '&mdash; smoking status, alcohol use, and physical activity.',
]))
story.append(Paragraph('Evaluation', h2_style))
story.append(Paragraph(
    'The primary outcome is categorical Net Reclassification Improvement (NRI) (Pencina et al., 2008), '
    'computed on three risk tiers defined by tertiles of Model A\u2019s predicted probability on the test '
    'set, applied identically to both models. Statistical uncertainty was assessed with a 500-resample '
    'bootstrap 95% confidence interval, resampling test individuals while holding tier cut points fixed. '
    'Continuous NRI (Pencina et al., 2011) is reported only as a sensitivity check, since it is known to '
    'overstate reclassification (Cook, 2012). Feature-level interpretability was assessed with SHAP '
    'using an exact linear explainer on the fitted Model B (no refitting).', body_style))

# 3. Results
story.append(Paragraph('3. Results and Limitations', h1_style))

table_data = [
    ['Metric', 'Value'],
    ['Model A AUC (measured only)', '0.7901'],
    ['Model B AUC (+ self-report)', '0.7919 (\u0394 +0.0018)'],
    ['Categorical NRI (headline)', '+0.0034'],
    ['95% bootstrap CI (500 resamples)', '[-0.0033, +0.0101] \u2014 includes 0'],
    ['Continuous NRI (sensitivity only)', '+0.1301'],
    ['Individuals reclassified', '851 / 17,129 (4.97%)'],
]
tbl = Table(table_data, colWidths=[3.4 * inch, 3.1 * inch])
tbl.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#D9E2F3')),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, 3), (1, 3), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9.5),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#AAAAAA')),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('TOPPADDING', (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ('LEFTPADDING', (0, 0), (-1, -1), 7),
]))
story.append(tbl)
story.append(Spacer(1, 6))

story.append(Paragraph(
    'The categorical NRI\u2019s 95% confidence interval includes zero, indicating that adding '
    'self-reported lifestyle variables does not produce a statistically significant improvement in '
    'risk-tier reclassification over the measured-factor-only model. This is corroborated by SHAP: '
    'across the test set, the three self-reported variables (physical activity, alcohol use, smoking) '
    'rank lowest in mean absolute SHAP value, well below the measured variables &mdash; systolic blood '
    'pressure alone has roughly 10x the mean importance of the most influential self-reported variable '
    '(physical activity).', body_style))

def fig(path, max_width_in, caption):
    im = PILImage.open(path)
    w, h = im.size
    ratio = h / w
    img = Image(path, width=max_width_in * inch, height=max_width_in * inch * ratio)
    img.hAlign = 'CENTER'
    return KeepTogether([Spacer(1, 2), img, Paragraph(caption, caption_style)])

story.append(fig(os.path.join(REPO, 'results', 'shap_summary_overall.png'), 4.0,
                  'Figure 1. SHAP summary for Model B, all test individuals. Self-reported variables '
                  '(active, alco, smoke) cluster at the bottom.'))

story.append(Paragraph(
    'A closer look at the 851 reclassified individuals reveals a directional pattern not visible in '
    'the aggregate NRI: among individuals reclassified to a <i>lower</i> risk tier, self-reported '
    'activity, alcohol, and smoking rates are very high (99.8%, 25.2%, 27.6% respectively); among those '
    'reclassified to a <i>higher</i> tier, these rates are near zero (0.2%, 0%, 2.6%). In other words, '
    'self-report status strongly predicts the <i>direction</i> of an individual\u2019s reclassification, '
    'even though it does not translate into a significant net improvement at the population level '
    '&mdash; self-reported lifestyle data appears to shift individual risk estimates without reliably '
    'improving population-level risk stratification.', body_style))

story.append(fig(os.path.join(REPO, 'results', 'shap_lifestyle_contribution.png'), 3.1,
                  'Figure 2. Mean |SHAP value| per feature; self-reported lifestyle variables highlighted in red.'))

story.append(Paragraph('Limitations', h2_style))
story.append(bullets([
    'Single primary dataset: a parallel analysis on a second, structurally different cardiovascular '
    'dataset by a teammate found the same qualitative pattern (non-significant categorical NRI), but '
    'that dataset lacks lifestyle self-report fields and used a different self-report proxy '
    '(clinician-classified chest pain type). It supports generalization of the NRI framework, not a '
    'direct replication of this specific lifestyle-self-report finding.',
    'Only logistic regression was evaluated; nonlinear models could interact with self-reported '
    'variables differently.',
    'Categorical NRI is sensitive to the choice of tier cut points (here, tertiles of Model A\u2019s '
    'probability); different clinically motivated thresholds could shift the result.',
    'Self-reported smoking, alcohol, and activity in this dataset are single binary survey items with '
    'no external validation against objective measurement, consistent with the broader literature on '
    'low validity of self-assessed cardiovascular risk behaviors (Goevaerts et al., 2025).',
]))

# 4. Next steps
story.append(Paragraph('4. Next Steps and Societal Impact', h1_style))
story.append(Paragraph('Next steps', h2_style))
story.append(bullets([
    'Extend the analysis to non-linear models (gradient boosting, calibrated random forest) to test '
    'whether the reclassification finding is specific to a linear decision boundary.',
    'Incorporate objectively measured behavioral proxies (e.g., accelerometry-derived activity) where '
    'available, to directly test the self-report vs. measured contrast within a single behavior.',
    'Formally test the sensitivity of categorical NRI to the tier-boundary definition.',
]))
story.append(Paragraph('Societal impact', h2_style))
story.append(Paragraph(
    'Many low-resource and remote screening tools rely on self-reported lifestyle questionnaires '
    'precisely because objective measurement (labs, imaging, wearables) is unavailable or costly. Our '
    'finding &mdash; that self-reported lifestyle data shifted many individuals\u2019 estimated risk '
    'without producing a statistically significant net improvement in population-level risk '
    'stratification &mdash; suggests these tools should not overweight self-report inputs relative to '
    'available measured factors, and that reclassification decisions driven primarily by self-report '
    'deserve additional scrutiny before being used to allocate limited clinical follow-up resources.',
    body_style))

story.append(Paragraph('AI Use Disclosure', h2_style))
story.append(Paragraph(
    'An AI coding assistant (Claude) was used to help build and verify the data pipeline, generate the '
    'SHAP analysis and reproducible notebook, and draft this report from results the team defined, ran, '
    'and validated. The research question, model specification, and NRI methodology were defined by the '
    'team.', body_style))

story.append(Paragraph('References', h1_style))
story.append(refs([
    'Pencina MJ, D\u2019Agostino RB Sr, D\u2019Agostino RB Jr, Vasan RS. Evaluating the added predictive '
    'ability of a new marker: from area under the ROC curve to reclassification and beyond. '
    '<i>Stat Med.</i> 2008;27(2):157-172.',
    'Pencina MJ, D\u2019Agostino RB Sr, Steyerberg EW. Extensions of net reclassification improvement '
    'calculations to measure usefulness of new biomarkers. <i>Stat Med.</i> 2011;30(1):11-21.',
    'Cook NR. Clinically Relevant Measures of Fit? A Note of Caution. <i>Am J Epidemiol.</i> '
    '2012;176(6):488-491.',
    'Kerr KF, Wang Z, Janes H, McClelland RL, Psaty BM, Pepe MS. Net reclassification indices for '
    'evaluating risk prediction instruments: a critical review. <i>Epidemiology.</i> 2014;25(1):114-121.',
    'Net Reclassification Index Statistics Do Not Help Assess New Risk Models. <i>Radiology.</i> 2023.',
    'Goevaerts WF, Heutinck JM, Van Leunen MMCJ, et al. Validity of self-assessment tools for '
    'cardiovascular risk behaviors: A systematic review. <i>Am J Prev Cardiol.</i> 2025.',
]))

doc = SimpleDocTemplate(OUT, pagesize=letter,
                         topMargin=0.55 * inch, bottomMargin=0.55 * inch,
                         leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                         title='Byte2Beat Summary Report')
doc.build(story)
print('Wrote', OUT)
