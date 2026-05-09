from flask import Flask, request, render_template, jsonify, send_file
import pickle, math, json, io, os
import pandas as pd
import numpy as np
import folium
from reportlab.lib.pagesizes import A4

app = Flask(__name__)

model   = pickle.load(open('Model/model.pkl', 'rb'))
le_city = pickle.load(open('Model/le_city.pkl', 'rb'))
le_type = pickle.load(open('Model/le_type.pkl', 'rb'))

df_raw = pd.read_excel('Dataset/crp.xlsx')
df     = pd.read_excel('Dataset/new_dataset.xlsx')

CITIES      = list(le_city.classes_)
CRIME_TYPES = list(le_type.classes_)

CITY_COORDS = {
    'Ahmedabad':(23.0225,72.5714),'Bengaluru':(12.9716,77.5946),'Chennai':(13.0827,80.2707),
    'Coimbatore':(11.0168,76.9558),'Delhi':(28.7041,77.1025),'Ghaziabad':(28.6692,77.4538),
    'Hyderabad':(17.3850,78.4867),'Indore':(22.7196,75.8577),'Jaipur':(26.9124,75.7873),
    'Kanpur':(26.4499,80.3319),'Kochi':(9.9312,76.2673),'Kolkata':(22.5726,88.3639),
    'Kozhikode':(11.2588,75.7804),'Lucknow':(26.8467,80.9462),'Mumbai':(19.0760,72.8777),
    'Nagpur':(21.1458,79.0882),'Patna':(25.5941,85.1376),'Pune':(18.5204,73.8567),
    'Surat':(21.1702,72.8311),
}
POPULATION = {
    'Ahmedabad':63.50,'Bengaluru':85.00,'Chennai':87.00,'Coimbatore':21.50,'Delhi':163.10,
    'Ghaziabad':23.60,'Hyderabad':77.50,'Indore':21.70,'Jaipur':30.70,'Kanpur':29.20,
    'Kochi':21.20,'Kolkata':141.10,'Kozhikode':20.30,'Lucknow':29.00,'Mumbai':184.10,
    'Nagpur':25.00,'Patna':20.50,'Pune':50.50,'Surat':45.80,
}
CRIME_ICONS = {
    'Murder':'🔪','Kidnapping':'🚨','Crime against women':'⚠️','Crime against children':'👶',
    'Crime Committed by Juveniles':'🧒','Crime against Senior Citizen':'👴',
    'Crime against SC':'📋','Crime against ST':'📋','Economic Offences':'💰','Cyber Crimes':'💻',
}

def get_population(city, year):
    base = POPULATION[city]
    return round(base + 0.01*(int(year)-2011)*base, 2)

# Pre-encode city/crime labels once — avoids re-encoding on every request
_CITY_ENC  = {c: int(le_city.transform([c])[0])  for c in CITIES}
_TYPE_ENC  = {t: int(le_type.transform([t])[0])  for t in CRIME_TYPES}
_FEAT_IMP  = [round(float(v),4) for v in model.feature_importances_]
_FORECAST_YEARS = list(range(2024, 2032))

def predict_one(city, crime_type, year):
    pop      = get_population(city, year)
    rate     = float(model.predict([[year, _CITY_ENC[city], pop, _TYPE_ENC[crime_type]]])[0])
    rate     = max(0, round(rate, 4))
    cases    = math.ceil(rate * pop)
    if rate <= 1:    status = 'Very Low'
    elif rate <= 5:  status = 'Low'
    elif rate <= 15: status = 'Moderate'
    elif rate <= 30: status = 'High'
    else:            status = 'Very High'
    return {'city':city,'crime_type':crime_type,'year':int(year),'population':pop,
            'crime_rate':rate,'estimated_cases':cases,'safety_status':status}

def forecast_rates(city, crime_type):
    """Forecast 2024-2031 using RF base + linear trend from last 4 years of data."""
    # RF batch prediction
    rows  = [[yr, _CITY_ENC[city], get_population(city, yr), _TYPE_ENC[crime_type]]
             for yr in _FORECAST_YEARS]
    base  = model.predict(rows)

    # Compute linear trend from last 4 historical years (2020-2023)
    hist  = df[(df['City']==city) & (df['Type']==crime_type)].sort_values('Year')
    tail  = hist[hist['Year'] >= 2020]
    if len(tail) >= 2:
        import numpy as np
        yrs   = tail['Year'].values.astype(float)
        rates = tail['Crime Rate'].values.astype(float)
        slope = np.polyfit(yrs, rates, 1)[0]   # change per year
    else:
        slope = 0.0

    # Apply trend on top of RF base, clamped at 0
    base_year = _FORECAST_YEARS[0]
    result = []
    for i, (yr, b) in enumerate(zip(_FORECAST_YEARS, base)):
        adjusted = float(b) + slope * i   # accumulate trend
        result.append(round(max(0, adjusted), 4))
    return result

def forecast_populations(city):
    """Return population in lakhs for each forecast year."""
    return [round(get_population(city, yr), 2) for yr in _FORECAST_YEARS]

@app.route('/')
def index():
    return render_template('index.html', cities=CITIES, crime_types=CRIME_TYPES)

@app.route('/predict', methods=['POST'])
def predict_result():
    city       = request.form['city']
    crime_type = request.form['crime']
    year       = int(request.form['year'])
    result     = predict_one(city, crime_type, year)
    hist       = df[(df['City']==city)&(df['Type']==crime_type)].sort_values('Year')
    hist_years = hist['Year'].tolist()
    hist_rates = [round(float(r),4) for r in hist['Crime Rate'].tolist()]
    fc_rates   = forecast_rates(city, crime_type)
    fc_pops    = forecast_populations(city)
    icon       = CRIME_ICONS.get(crime_type,'📊')
    return render_template('result.html', result=result, icon=icon,
        hist_years=json.dumps(hist_years), hist_rates=json.dumps(hist_rates),
        forecast_years=json.dumps(_FORECAST_YEARS), forecast_rates=json.dumps(fc_rates),
        forecast_pops=json.dumps(fc_pops),
        feat_names=json.dumps(['Year','City','Population','Crime Type']),
        importances=json.dumps(_FEAT_IMP),
        cities=CITIES, crime_types=CRIME_TYPES)

@app.route('/dashboard')
def dashboard():
    city  = request.args.get('city','Mumbai')
    year  = int(request.args.get('year',2024))
    pop   = get_population(city, year)
    rows  = [[year, _CITY_ENC[city], pop, _TYPE_ENC[ct]] for ct in CRIME_TYPES]
    preds = model.predict(rows)
    results = []
    for ct, raw in zip(CRIME_TYPES, preds):
        rate   = round(max(0, float(raw)), 4)
        cases  = math.ceil(rate * pop)
        status = 'Very Low' if rate<=1 else 'Low' if rate<=5 else 'Moderate' if rate<=15 else 'High' if rate<=30 else 'Very High'
        results.append({'city':city,'crime_type':ct,'year':year,'population':pop,
                        'crime_rate':rate,'estimated_cases':cases,'safety_status':status,
                        'icon':CRIME_ICONS.get(ct,'📊')})
    results.sort(key=lambda x: x['crime_rate'], reverse=True)
    return render_template('dashboard.html', city=city, year=year, results=results,
        cities=CITIES,
        chart_labels=json.dumps([r['crime_type'] for r in results]),
        chart_rates=json.dumps([r['crime_rate'] for r in results]))

@app.route('/compare')
def compare():
    city1 = request.args.get('city1','Mumbai')
    city2 = request.args.get('city2','Delhi')
    crime = request.args.get('crime','Murder')
    year  = int(request.args.get('year',2024))
    r1 = predict_one(city1,crime,year)
    r2 = predict_one(city2,crime,year)
    h1 = df[(df['City']==city1)&(df['Type']==crime)].sort_values('Year')
    h2 = df[(df['City']==city2)&(df['Type']==crime)].sort_values('Year')
    years  = h1['Year'].tolist()
    rates1 = [round(float(r),4) for r in h1['Crime Rate'].tolist()]
    rates2 = [round(float(r),4) for r in h2['Crime Rate'].tolist()]
    # batch predict all crimes for both cities in 2 calls
    rows1 = [[year,_CITY_ENC[city1],get_population(city1,year),_TYPE_ENC[ct]] for ct in CRIME_TYPES]
    rows2 = [[year,_CITY_ENC[city2],get_population(city2,year),_TYPE_ENC[ct]] for ct in CRIME_TYPES]
    all_r1 = [round(max(0,float(v)),4) for v in model.predict(rows1)]
    all_r2 = [round(max(0,float(v)),4) for v in model.predict(rows2)]
    return render_template('compare.html', city1=city1, city2=city2, crime=crime, year=year,
        r1=r1, r2=r2, cities=CITIES, crime_types=CRIME_TYPES,
        hist_years=json.dumps(years), hist_rates1=json.dumps(rates1), hist_rates2=json.dumps(rates2),
        all_crimes=json.dumps(CRIME_TYPES), all_r1=json.dumps(all_r1), all_r2=json.dumps(all_r2))

@app.route('/heatmap')
def heatmap():
    crime = request.args.get('crime','Murder')
    year  = int(request.args.get('year',2024))

    # batch predict all cities in ONE call
    rows       = [[year,_CITY_ENC[c],get_population(c,year),_TYPE_ENC[crime]] for c in CITIES]
    raw        = model.predict(rows)
    rates_list = [round(max(0,float(v)),4) for v in raw]
    max_rate   = max(rates_list) if rates_list else 1

    m = folium.Map(location=[20.5937,78.9629], zoom_start=5, tiles='CartoDB positron')
    for city, rate in zip(CITIES, rates_list):
        lat,lon = CITY_COORDS[city]
        norm    = rate / max_rate
        pop     = get_population(city, year)
        cases   = math.ceil(rate * pop)
        status  = 'Very Low' if rate<=1 else 'Low' if rate<=5 else 'Moderate' if rate<=15 else 'High' if rate<=30 else 'Very High'
        col     = '#22c55e' if norm<0.2 else '#84cc16' if norm<0.4 else '#f59e0b' if norm<0.6 else '#f97316' if norm<0.8 else '#ef4444'
        popup_html = (f"<div style='font-family:sans-serif;min-width:160px'>"
                      f"<b style='font-size:15px'>{city}</b><br>"
                      f"<span style='color:#666'>{crime}</span><br><hr style='margin:4px 0'>"
                      f"<b>Crime Rate:</b> {rate:.2f}<br>"
                      f"<b>Est. Cases:</b> {cases}<br>"
                      f"<b>Population:</b> {pop} L<br>"
                      f"<b>Status:</b> <span style='color:{col};font-weight:bold'>{status}</span></div>")
        folium.CircleMarker(location=[lat,lon], radius=8+norm*22,
            color=col, fill=True, fill_color=col, fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=220),
            tooltip=f"{city}: {rate:.2f}").add_to(m)
        folium.Marker(location=[lat,lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:10px;font-weight:bold;color:#1e293b;white-space:nowrap;margin-top:-8px;margin-left:14px">{city}</div>',
                icon_size=(100,20))).add_to(m)
    map_html  = m._repr_html_()
    city_data = sorted(zip(CITIES,rates_list), key=lambda x:x[1], reverse=True)
    return render_template('heatmap.html', map_html=map_html, crime=crime, year=year,
        crime_types=CRIME_TYPES, city_data=city_data)

@app.route('/trends')
def trends():
    city  = request.args.get('city','Mumbai')
    crime = request.args.get('crime','Murder')
    hist  = df[(df['City']==city)&(df['Type']==crime)].sort_values('Year')
    hist_years = hist['Year'].tolist()
    hist_rates = [round(float(r),4) for r in hist['Crime Rate'].tolist()]
    fc_rates   = forecast_rates(city, crime)   # batch
    # Batch all crime-avg predictions in one model.predict call
    years_range = list(range(2014,2022))
    rows, keys = [], []
    for ct in CRIME_TYPES:
        for yr in years_range:
            rows.append([yr, _CITY_ENC[city], get_population(city,yr), _TYPE_ENC[ct]])
            keys.append(ct)
    preds = model.predict(rows)
    crime_totals = {ct: [] for ct in CRIME_TYPES}
    for ct, val in zip(keys, preds):
        crime_totals[ct].append(max(0, float(val)))
    crime_avgs = {ct: round(sum(v)/len(v),2) for ct,v in crime_totals.items()}
    crime_avgs_sorted = dict(sorted(crime_avgs.items(),key=lambda x:x[1],reverse=True))
    return render_template('trends.html', city=city, crime=crime, cities=CITIES, crime_types=CRIME_TYPES,
        hist_years=json.dumps(hist_years), hist_rates=json.dumps(hist_rates),
        forecast_years=json.dumps(_FORECAST_YEARS), forecast_rates=json.dumps(fc_rates),
        forecast_pops=json.dumps(forecast_populations(city)),
        crime_avg_labels=json.dumps(list(crime_avgs_sorted.keys())),
        crime_avg_vals=json.dumps(list(crime_avgs_sorted.values())))

@app.route('/api/predict')
def api_predict():
    city  = request.args.get('city')
    crime = request.args.get('crime')
    year  = request.args.get('year', type=int)
    if not all([city,crime,year]):
        return jsonify({'error':'city, crime, year required'}),400
    if city not in CITIES:
        return jsonify({'error':f'Unknown city'}),400
    if crime not in CRIME_TYPES:
        return jsonify({'error':f'Unknown crime type'}),400
    return jsonify(predict_one(city,crime,year))

@app.route('/api/dashboard')
def api_dashboard():
    city = request.args.get('city')
    year = request.args.get('year',type=int,default=2024)
    if not city or city not in CITIES:
        return jsonify({'error':'Valid city required'}),400
    return jsonify([predict_one(city,ct,year) for ct in CRIME_TYPES])

@app.route('/api/cities')
def api_cities():
    return jsonify(CITIES)

@app.route('/api/crime-types')
def api_crime_types():
    return jsonify(CRIME_TYPES)

@app.route('/download-pdf')
def download_pdf():
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.utils import ImageReader
    import datetime

    city   = request.args.get('city','Mumbai')
    crime  = request.args.get('crime','Murder')
    year   = int(request.args.get('year', 2024))
    result = predict_one(city, crime, year)

    # ── batch forecast ────────────────────────────────────────────────────
    fc_rows   = [[fy,_CITY_ENC[city],get_population(city,fy),_TYPE_ENC[crime]] for fy in range(2024,2032)]
    fc_preds  = model.predict(fc_rows)
    fc_data   = [(fy, round(max(0,float(v)),4), math.ceil(max(0,float(v))*get_population(city,fy)))
                 for fy,v in zip(range(2024,2032), fc_preds)]

    hist      = df[(df['City']==city)&(df['Type']==crime)].sort_values('Year')
    hist_data = [(int(r['Year']),round(float(r['Crime Rate']),4),
                  math.ceil(float(r['Crime Rate'])*get_population(city,int(r['Year']))))
                 for _,r in hist.iterrows()]

    # ── color helpers ─────────────────────────────────────────────────────
    def hex2rgb(h):
        h=h.lstrip('#')
        return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))

    STATUS_COLORS = {
        'Very Low': '#10b981','Low': '#84cc16','Moderate': '#f59e0b',
        'High': '#f97316','Very High': '#ff3b3b'
    }
    NAVY   = hex2rgb('0D1B2A')
    WHITE  = (1,1,1)
    LGRAY  = hex2rgb('F1F5F9')
    MGRAY  = hex2rgb('E2E8F0')
    DGRAY  = hex2rgb('475569')
    CGRAY  = hex2rgb('CBD5E1')
    ACCENT = hex2rgb('2563EB')
    status_col = hex2rgb(STATUS_COLORS.get(result['safety_status'],'#2563EB'))

    def rate_color(rate):
        if rate<=1:  return hex2rgb('#10b981')
        if rate<=5:  return hex2rgb('#84cc16')
        if rate<=15: return hex2rgb('#f59e0b')
        if rate<=30: return hex2rgb('#f97316')
        return hex2rgb('#ff3b3b')

    # ── canvas setup ──────────────────────────────────────────────────────
    buf = io.BytesIO()
    W, H = A4   # 595 x 842
    c_pdf = rl_canvas.Canvas(buf, pagesize=A4)

    def new_page():
        c_pdf.showPage()

    def draw_page_bg():
        # white base
        c_pdf.setFillColorRGB(*WHITE)
        c_pdf.rect(0,0,W,H,fill=1,stroke=0)
        # left accent bar
        c_pdf.setFillColorRGB(*ACCENT)
        c_pdf.rect(0,0,5,H,fill=1,stroke=0)
        # header strip
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.rect(0,H-56,W,56,fill=1,stroke=0)
        # footer strip
        c_pdf.setFillColorRGB(*LGRAY)
        c_pdf.rect(0,0,W,32,fill=1,stroke=0)
        c_pdf.setFillColorRGB(*DGRAY)
        c_pdf.setFont('Helvetica',8)
        c_pdf.drawString(14, 11, f'CrimeScope India  |  NCRB Dataset 2014-2023  |  Generated {datetime.date.today().strftime("%d %B %Y")}')
        page_num = c_pdf.getPageNumber()
        c_pdf.drawRightString(W-14, 11, f'Page {page_num}')

    def header_text(title, subtitle=''):
        c_pdf.setFillColorRGB(*WHITE)
        c_pdf.setFont('Helvetica-Bold',15)
        c_pdf.drawString(14, H-37, 'CRIMESCOPE')
        c_pdf.setFont('Helvetica',8)
        c_pdf.setFillColorRGB(0.6,0.7,0.85)
        c_pdf.drawString(14, H-49, 'INDIA  |  Crime Intelligence Report')
        c_pdf.setFillColorRGB(*WHITE)
        c_pdf.setFont('Helvetica-Bold',13)
        c_pdf.drawRightString(W-14, H-36, title)
        if subtitle:
            c_pdf.setFont('Helvetica',8)
            c_pdf.setFillColorRGB(0.6,0.7,0.85)
            c_pdf.drawRightString(W-14, H-49, subtitle)

    def section_label(x, y, text, color=None):
        col = color or ACCENT
        c_pdf.setFillColorRGB(*col)
        c_pdf.rect(x, y-2, 3, 14, fill=1, stroke=0)
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica-Bold', 10)
        c_pdf.drawString(x+8, y, text)

    def draw_hline(y, x1=14, x2=None, color=None, thick=0.5):
        x2 = x2 or W-14
        c_pdf.setStrokeColorRGB(*(color or MGRAY))
        c_pdf.setLineWidth(thick)
        c_pdf.line(x1, y, x2, y)

    def info_pill(x, y, label, value, w=120, label_col=None):
        # card background
        c_pdf.setFillColorRGB(*LGRAY)
        c_pdf.roundRect(x, y, w, 38, 4, fill=1, stroke=0)
        c_pdf.setFillColorRGB(*(label_col or DGRAY))
        c_pdf.setFont('Helvetica', 7)
        c_pdf.drawString(x+8, y+27, label.upper())
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica-Bold', 11)
        c_pdf.drawString(x+8, y+10, str(value))

    def draw_mini_bar(x, y, bw, bh, values, labels, bar_color_fn, max_val=None):
        if not values: return
        mv = max_val or max(values) or 1
        bar_w = bw / len(values)
        for i,(v,lbl) in enumerate(zip(values,labels)):
            bx = x + i*bar_w
            fh = (v/mv) * bh
            c_pdf.setFillColorRGB(*LGRAY)
            c_pdf.rect(bx+1, y, bar_w-2, bh, fill=1, stroke=0)
            c_pdf.setFillColorRGB(*bar_color_fn(v))
            c_pdf.rect(bx+1, y, bar_w-2, fh, fill=1, stroke=0)
            c_pdf.setFillColorRGB(*DGRAY)
            c_pdf.setFont('Helvetica',6)
            c_pdf.drawCentredString(bx+bar_w/2, y-9, str(lbl))
            c_pdf.setFont('Helvetica-Bold',6)
            c_pdf.setFillColorRGB(*NAVY)
            c_pdf.drawCentredString(bx+bar_w/2, y+fh+2, f'{v:.1f}')

    # ════════════════════════════════════════════════════════════════════
    # PAGE 1 — Cover + Summary
    # ════════════════════════════════════════════════════════════════════
    draw_page_bg()
    header_text('PREDICTION REPORT', f'{city.upper()}  |  {year}')

    y = H - 80

    # ── Big hero section ─────────────────────────────────────────────
    # Crime type banner
    c_pdf.setFillColorRGB(*NAVY)
    c_pdf.roundRect(14, y-50, W-28, 58, 6, fill=1, stroke=0)
    c_pdf.setFillColorRGB(*WHITE)
    c_pdf.setFont('Helvetica-Bold', 18)
    c_pdf.drawCentredString(W/2, y-16, crime.upper())
    c_pdf.setFont('Helvetica', 9)
    c_pdf.setFillColorRGB(0.6,0.7,0.85)
    c_pdf.drawCentredString(W/2, y-34, f'{city}  ·  {year}  ·  NCRB Intelligence Report')

    y -= 70

    # ── Four stat cards ───────────────────────────────────────────────
    card_w = (W-28-12) / 4
    stats = [
        ('CRIME RATE',    f"{result['crime_rate']:.4f}", 'per lakh pop.', ACCENT),
        ('EST. CASES',    f"{result['estimated_cases']:,}", 'total cases',  hex2rgb('#7c3aed')),
        ('POPULATION',    f"{result['population']}L",      'city pop.',    hex2rgb('#0891b2')),
        ('RISK LEVEL',    result['safety_status'],          'safety status', status_col),
    ]
    for i,(lbl,val,sub,col) in enumerate(stats):
        cx = 14 + i*(card_w+4)
        # card
        c_pdf.setFillColorRGB(*LGRAY)
        c_pdf.roundRect(cx, y-58, card_w, 60, 5, fill=1, stroke=0)
        # top accent
        c_pdf.setFillColorRGB(*col)
        c_pdf.roundRect(cx, y+0, card_w, 4, 2, fill=1, stroke=0)
        # label
        c_pdf.setFillColorRGB(*DGRAY)
        c_pdf.setFont('Helvetica',7)
        c_pdf.drawString(cx+8, y-12, lbl)
        # value
        c_pdf.setFillColorRGB(*col)
        c_pdf.setFont('Helvetica-Bold',13)
        c_pdf.drawString(cx+8, y-30, val)
        # sub
        c_pdf.setFillColorRGB(*DGRAY)
        c_pdf.setFont('Helvetica',7)
        c_pdf.drawString(cx+8, y-46, sub)

    y -= 76

    # ── Summary table ─────────────────────────────────────────────────
    section_label(14, y, 'PREDICTION SUMMARY')
    y -= 20
    draw_hline(y+1)
    y -= 4

    rows_summary = [
        ('City',             city),
        ('Crime Type',       crime),
        ('Prediction Year',  str(year)),
        ('Population',       f"{result['population']} Lakhs"),
        ('Crime Rate',       f"{result['crime_rate']:.4f} per lakh"),
        ('Estimated Cases',  f"{result['estimated_cases']:,}"),
        ('Risk Level',       result['safety_status']),
        ('Model',            'Random Forest  |  R² = 0.942  |  MAE = 2.24'),
        ('Data Source',      'NCRB 2014-2023 (19 cities · 10 crime types)'),
    ]
    row_h = 22
    for i,(k,v) in enumerate(rows_summary):
        ry = y - i*row_h
        if i%2==0:
            c_pdf.setFillColorRGB(*LGRAY)
            c_pdf.rect(14, ry-row_h+4, W-28, row_h, fill=1, stroke=0)
        c_pdf.setFillColorRGB(*DGRAY)
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(22, ry-10, k)
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica',9)
        if k=='Risk Level':
            c_pdf.setFillColorRGB(*status_col)
            c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(200, ry-10, v)
        draw_hline(ry-row_h+4, color=CGRAY, thick=0.3)

    y -= len(rows_summary)*row_h + 16

    # ── Mini bar chart — historical ──────────────────────────────────
    section_label(14, y, 'HISTORICAL TREND  (2014 – 2021)')
    y -= 22
    if hist_data:
        hist_vals   = [r[1] for r in hist_data]
        hist_labels = [str(r[0]) for r in hist_data]
        chart_h = min(80, y - 50)
        if chart_h > 20:
            draw_mini_bar(14, y-chart_h, W-28, chart_h, hist_vals, hist_labels, rate_color)
        y -= chart_h + 20

    new_page()

    # ════════════════════════════════════════════════════════════════════
    # PAGE 2 — Historical table + Forecast
    # ════════════════════════════════════════════════════════════════════
    draw_page_bg()
    header_text('HISTORICAL DATA  &  FORECAST', f'{city.upper()}  ·  {crime.upper()}')

    y = H - 80

    # ── Historical table ──────────────────────────────────────────────
    section_label(14, y, 'HISTORICAL CRIME RATES  (2014 – 2021)')
    y -= 20
    # header row
    col_w = [60, 130, 120, 120, 120]
    headers_h = ['YEAR','CRIME RATE','EST. CASES','POPULATION (L)','YoY CHANGE']
    c_pdf.setFillColorRGB(*NAVY)
    c_pdf.rect(14, y-18, W-28, 20, fill=1, stroke=0)
    c_pdf.setFillColorRGB(*WHITE)
    c_pdf.setFont('Helvetica-Bold', 8)
    cx = 22
    for h2,cw in zip(headers_h, col_w):
        c_pdf.drawString(cx, y-13, h2)
        cx += cw
    y -= 18

    prev_rate = None
    for i,(yr,rate,cases) in enumerate(hist_data):
        row_y = y - i*20
        if i%2==0:
            c_pdf.setFillColorRGB(*LGRAY)
            c_pdf.rect(14, row_y-16, W-28, 20, fill=1, stroke=0)
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(22, row_y-11, str(yr))
        c_pdf.setFillColorRGB(*rate_color(rate))
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(82, row_y-11, f'{rate:.4f}')
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica',9)
        c_pdf.drawString(212, row_y-11, f'{cases:,}')
        pop = get_population(city, yr)
        c_pdf.drawString(332, row_y-11, f'{pop}')
        if prev_rate is not None:
            diff = rate - prev_rate
            c_pdf.setFillColorRGB(*hex2rgb('#10b981') if diff<=0 else hex2rgb('#f97316'))
            c_pdf.setFont('Helvetica-Bold',9)
            arrow = 'v' if diff<=0 else '^'
            c_pdf.drawString(452, row_y-11, f'{arrow} {abs(diff):.3f}')
        prev_rate = rate
        draw_hline(row_y-16, color=CGRAY, thick=0.3)

    y -= len(hist_data)*20 + 20

    # ── Forecast bar chart ────────────────────────────────────────────
    section_label(14, y, 'ML FORECAST  (2022 – 2030)  |  NCRB data trained up to 2023')
    y -= 22
    fc_vals   = [r[1] for r in fc_data]
    fc_labels = [str(r[0]) for r in fc_data]
    chart_h2 = min(75, y-60)
    if chart_h2 > 20:
        draw_mini_bar(14, y-chart_h2, W-28, chart_h2, fc_vals, fc_labels, rate_color)
    y -= chart_h2 + 24

    # ── Forecast table ────────────────────────────────────────────────
    c_pdf.setFillColorRGB(*NAVY)
    c_pdf.rect(14, y-18, W-28, 20, fill=1, stroke=0)
    c_pdf.setFillColorRGB(*WHITE)
    c_pdf.setFont('Helvetica-Bold',8)
    for txt, xp in [('YEAR',22),('PREDICTED RATE',82),('EST. CASES',212),('POPULATION (L)',332),('RISK LEVEL',452)]:
        c_pdf.drawString(xp, y-13, txt)
    y -= 18

    for i,(fy,fr,fc_cases) in enumerate(fc_data):
        row_y = y - i*20
        if i%2==0:
            c_pdf.setFillColorRGB(*LGRAY)
            c_pdf.rect(14, row_y-16, W-28, 20, fill=1, stroke=0)
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(22, row_y-11, str(fy))
        c_pdf.setFillColorRGB(*rate_color(fr))
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(82, row_y-11, f'{fr:.4f}')
        c_pdf.setFillColorRGB(*NAVY)
        c_pdf.setFont('Helvetica',9)
        c_pdf.drawString(212, row_y-11, f'{fc_cases:,}')
        c_pdf.drawString(332, row_y-11, f'{get_population(city,fy)}')
        st = 'Very Low' if fr<=1 else 'Low' if fr<=5 else 'Moderate' if fr<=15 else 'High' if fr<=30 else 'Very High'
        c_pdf.setFillColorRGB(*rate_color(fr))
        c_pdf.setFont('Helvetica-Bold',9)
        c_pdf.drawString(452, row_y-11, st)
        draw_hline(row_y-16, color=CGRAY, thick=0.3)

    y -= len(fc_data)*20 + 24

    # ── Disclaimer ────────────────────────────────────────────────────
    c_pdf.setFillColorRGB(*hex2rgb('FFFBEB'))
    c_pdf.roundRect(14, y-32, W-28, 36, 4, fill=1, stroke=0)
    c_pdf.setFillColorRGB(*hex2rgb('92400E'))
    c_pdf.setFont('Helvetica-Bold',8)
    c_pdf.drawString(22, y-12, 'DISCLAIMER:')
    c_pdf.setFont('Helvetica',8)
    c_pdf.drawString(90, y-12, 'Predictions are ML estimates (R²=0.942) trained on NCRB data (2014-2023). Not for legal/policy use.')
    c_pdf.setFont('Helvetica',7)
    c_pdf.setFillColorRGB(*DGRAY)
    c_pdf.drawString(22, y-24, 'Forecasts beyond 2023 are model projections. Population estimated at 1% annual growth from 2011 census.')

    # ── Save ─────────────────────────────────────────────────────────
    c_pdf.save()
    buf.seek(0)
    fname = f"CrimeScope_{city}_{crime.replace(' ','_')}_{year}.pdf"
    return send_file(buf, mimetype='application/pdf', as_attachment=True, download_name=fname)


if __name__ == '__main__':
    app.run(debug=True)
