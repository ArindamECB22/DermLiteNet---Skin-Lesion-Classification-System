from flask import Flask, render_template, request, redirect, session, send_file
import os
import uuid
from datetime import datetime
from fpdf import FPDF

from inference import predict_image

app = Flask(__name__)
app.secret_key = "skin_lesion_secret"

UPLOAD_FOLDER = "uploads"
DATA_FOLDER = "Patient_Data/TXT"
REPORT_FOLDER = "Patient_Data/Reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ------------------------------
# HOME (PATIENT FORM)
# ------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ------------------------------
# STORE PATIENT DATA
# ------------------------------
@app.route("/start", methods=["POST"])
def start():

    patient_id = str(uuid.uuid4())[:8].upper()

    session["patient"] = {
        "id": patient_id,
        "name": request.form["name"],
        "age": request.form["age"],
        "gender": request.form["gender"],
        "contact": request.form["contact"],
        "time": str(datetime.now())
    }

    return redirect("/upload_page")


# ------------------------------
# UPLOAD PAGE
# ------------------------------
@app.route("/upload_page")
def upload_page():
    return render_template("upload.html")


# ------------------------------
# PREDICT
# ------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    patient_id = session["patient"]["id"]

    img_path = os.path.join(UPLOAD_FOLDER, patient_id + ".jpg")
    file.save(img_path)

    prediction = predict_image(img_path)

    session["result"] = {
        "image": img_path,
        "detected": True,
        "lesion": prediction["class"],
        "confidence": prediction["confidence"]
        }

    return render_template(
        "report.html",
        patient=session["patient"],
        result=session["result"]
    )


# ------------------------------
# DOWNLOAD REPORT
# ------------------------------
@app.route("/download_report")
def download_report():

    patient = session["patient"]
    result = session["result"]

    patient_id = patient["id"]

    txt_path = f"{DATA_FOLDER}/{patient_id}.txt"
    with open(txt_path, "w") as f:
        f.write(str(patient))
        f.write("\n")
        f.write(str(result))

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt="Skin Lesion Report", ln=True)

    pdf.ln(10)

    for k, v in patient.items():
        pdf.cell(200, 10, txt=f"{k}: {v}", ln=True)

    pdf.ln(10)

    pdf.cell(200, 10, txt=f"Detected: {result['detected']}", ln=True)
    pdf.cell(200, 10, txt=f"Lesion Type: {result['lesion']}", ln=True)
    pdf.cell(200, 10, txt=f"Confidence: {result['confidence']:.2f}", ln=True)

    pdf_path = f"{REPORT_FOLDER}/{patient_id}.pdf"
    pdf.output(pdf_path)

    return send_file(pdf_path, as_attachment=True)


# ------------------------------
# RUN APP
# ------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)