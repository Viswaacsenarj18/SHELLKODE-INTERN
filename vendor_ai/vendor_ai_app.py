import gradio as gr
import pandas as pd
from datetime import datetime, timedelta
import os, tempfile, re
import logging
import numpy as np

from PIL import Image, ImageEnhance
import pytesseract
from pdf2image import convert_from_path

# Setup logging
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# -------------------------
# CONFIG
# -------------------------
POPPLER_PATH = r"C:\poppler\Library\bin"
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
INTEREST_RATE = 0.12

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# -------------------------
# IMAGE PREPROCESSING
# -------------------------
def preprocess_image(img):
    """Professional image preprocessing for OCR"""
    # Convert to grayscale
    img = img.convert("L")
    
    # Increase resolution for better OCR
    img = img.resize((img.width * 3, img.height * 3), Image.Resampling.LANCZOS)
    
    # Enhance contrast significantly
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(4.0)
    
    # Increase brightness for light text
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(1.2)
    
    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(4.0)
    
    # Apply binarization threshold
    img_array = np.array(img)
    threshold = 127
    img_array = np.where(img_array > threshold, 255, 0).astype(np.uint8)
    img = Image.fromarray(img_array)
    
    return img

# -------------------------
# ADVANCED LINE-BASED OCR EXTRACTION
# -------------------------
def extract_from_text(text):
    """
    Professional extraction with multiple pattern strategies.
    Handles various text formats and layouts.
    """
    data = {
        "base_price": 0,
        "gst_percent": 0,
        "freight": 0,
        "delivery_days": 1,
        "payment_days": 0
    }

    if not text or len(text.strip()) == 0:
        return data

    # Clean and normalize text
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    
    # ============= BASE PRICE EXTRACTION =============
    base_price = 0
    # Pattern 1: "Base Price: 50000" or "BASE PRICE 50000"
    m = re.search(r'base\s*price[:\s]+(\d{4,})', text, re.IGNORECASE)
    if m:
        base_price = int(m.group(1))
    else:
        # Pattern 2: "Price: 50000" (if specific)
        m = re.search(r'(?:unit\s+)?price[:\s]+(\d{4,})', text, re.IGNORECASE)
        if m:
            base_price = int(m.group(1))
    
    if base_price > 0:
        data["base_price"] = base_price
    
    # ============= GST PERCENT EXTRACTION =============
    gst_percent = 0
    # Pattern 1: "GST 18" or "GST: 18%"
    m = re.search(r'gst\s*[:\s]+(\d{1,2})\s*%?', text, re.IGNORECASE)
    if m:
        gst_val = int(m.group(1))
        if 0 < gst_val <= 100:
            gst_percent = gst_val
    else:
        # Pattern 2: "Tax Percent 18"
        m = re.search(r'(?:tax|gst)\s+percent[:\s]+(\d{1,2})', text, re.IGNORECASE)
        if m:
            gst_val = int(m.group(1))
            if 0 < gst_val <= 100:
                gst_percent = gst_val
    
    if gst_percent > 0:
        data["gst_percent"] = gst_percent
    
    # ============= FREIGHT EXTRACTION =============
    freight = 0
    # Pattern 1: "Freight: 5000" or "Shipping 5000"
    m = re.search(r'(?:freight|shipping|delivery\s+charge)[:\s]+(\d{2,})', text, re.IGNORECASE)
    if m:
        freight = int(m.group(1))
    
    if freight >= 0:
        data["freight"] = freight
    
    # ============= DELIVERY DAYS EXTRACTION =============
    delivery_days = 1
    # Pattern 1: "Delivery Days: 7" or "Delivery: 7 days"
    m = re.search(r'delivery\s+(?:days|time|in)[:\s]+(\d+)\s*(?:days)?', text, re.IGNORECASE)
    if m:
        del_val = int(m.group(1))
        if del_val >= 1:
            delivery_days = del_val
    else:
        # Pattern 2: "Days: 7"
        m = re.search(r'days[:\s]+(\d+)', text, re.IGNORECASE)
        if m:
            del_val = int(m.group(1))
            if del_val >= 1:
                delivery_days = del_val
    
    data["delivery_days"] = delivery_days
    
    # ============= PAYMENT DAYS EXTRACTION =============
    payment_days = 0
    # Pattern 1: "Payment Days: 30" or "Payment Terms: 30 days"
    m = re.search(r'payment\s+(?:days|terms)[:\s]+(\d+)\s*(?:days)?', text, re.IGNORECASE)
    if m:
        pay_val = int(m.group(1))
        if pay_val >= 0:
            payment_days = pay_val
    else:
        # Pattern 2: "Terms: 30"
        m = re.search(r'(?:terms|credit)[:\s]+(\d+)\s*(?:days)?', text, re.IGNORECASE)
        if m:
            pay_val = int(m.group(1))
            if pay_val >= 0:
                payment_days = pay_val
    
    data["payment_days"] = payment_days
    
    return data

# -------------------------
# OCR IMAGE (PROFESSIONAL)
# -------------------------
def ocr_extract_from_image(image):
    """Extract data from image with OCR using professional settings"""
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        
        # Preprocess for better OCR
        processed = preprocess_image(image)
        
        # Extract text with enhanced config
        text = pytesseract.image_to_string(
            processed,
            config='--oem 3 --psm 6 -c tesseract_create_hocr=1'
        )
        
        # Fallback: if text is empty or very short, try different PSM
        if not text or len(text.strip()) < 10:
            text = pytesseract.image_to_string(
                processed,
                config='--oem 3 --psm 3'
            )
        
        if not text or len(text.strip()) < 10:
            text = pytesseract.image_to_string(
                processed,
                config='--oem 3 --psm 11'
            )
        
        # Extract values from OCR text
        data = extract_from_text(text)
        
        # Log extracted text for debugging
        if text and len(text.strip()) > 0:
            logger.info(f"OCR Text: {text[:200]}")
        
        return data
        
    except Exception as e:
        logger.error(f"OCR extraction error: {str(e)}")
        return {"base_price": 0, "gst_percent": 0, "freight": 0, "delivery_days": 1, "payment_days": 0}

# -------------------------
# PDF → OCR (PROFESSIONAL)
# -------------------------
def extract_from_pdf(pdf_path):
    """Extract data from PDF with multi-page OCR"""
    try:
        pages = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
        
        if not pages:
            logger.warning(f"No pages extracted from PDF: {pdf_path}")
            return {"base_price": 0, "gst_percent": 0, "freight": 0, "delivery_days": 1, "payment_days": 0}
        
        # Try first 3 pages (in case data is on different page)
        for page_num, page in enumerate(pages[:3]):
            data = ocr_extract_from_image(page)
            
            # If we found good data, return it
            if data.get("base_price", 0) > 0 and data.get("gst_percent", 0) > 0:
                logger.info(f"Extracted data from PDF page {page_num + 1}")
                return data
        
        # Return data from first page even if incomplete
        if pages:
            return ocr_extract_from_image(pages[0])
        
        return {"base_price": 0, "gst_percent": 0, "freight": 0, "delivery_days": 1, "payment_days": 0}
        
    except Exception as e:
        logger.error(f"PDF extraction error: {str(e)}")
        return {"base_price": 0, "gst_percent": 0, "freight": 0, "delivery_days": 1, "payment_days": 0}

# -------------------------
# COST CALCULATION + VALIDATION
# -------------------------
def normalize(data):
    # Validate required fields
    errors = []
    
    if not data.get("base_price") or data["base_price"] < 100:
        errors.append(f"Invalid base price: {data.get('base_price', 0)}")
    
    if not data.get("gst_percent") or data["gst_percent"] <= 0 or data["gst_percent"] > 100:
        errors.append(f"Invalid GST %: {data.get('gst_percent', 0)}")
    
    if data.get("delivery_days", 0) < 1:
        errors.append(f"Invalid delivery days: {data.get('delivery_days', 0)}")
    
    # Mark invalid records with infinity cost
    if errors:
        data["total_landed_cost"] = float("inf")
        data["validation_errors"] = ", ".join(errors)
        return data

    gst = data["base_price"] * data["gst_percent"] / 100
    subtotal = data["base_price"] + gst + data.get("freight", 0)
    interest = subtotal * INTEREST_RATE * (max(0, data.get("payment_days", 0)) / 365)

    data.update({
        "gst_amount": round(gst, 2),
        "interest_cost": round(interest, 2),
        "total_landed_cost": round(subtotal + interest, 2),
        "delivery_date": (
            datetime.today() + timedelta(days=int(data.get("delivery_days", 1)))
        ).strftime("%Y-%m-%d"),
        "validation_errors": ""
    })
    return data

# -------------------------
# FILE PROCESSING
# -------------------------
def process_files(files):
    if not files:
        return None, None, "❌ Please upload at least one vendor file."
    
    rows = []
    errors = []

    for file in files:
        try:
            ext = os.path.splitext(file.name)[1].lower()
            vendor_name = os.path.basename(file.name)

            if ext == ".csv":
                df_temp = pd.read_csv(file.name)
                if df_temp.empty:
                    errors.append(f"⚠️ {vendor_name}: CSV is empty")
                    continue
                row = df_temp.iloc[0].to_dict()
                source = "CSV"

            elif ext == ".xlsx":
                df_temp = pd.read_excel(file.name)
                if df_temp.empty:
                    errors.append(f"⚠️ {vendor_name}: Excel is empty")
                    continue
                row = df_temp.iloc[0].to_dict()
                source = "EXCEL"

            elif ext in [".png", ".jpg", ".jpeg"]:
                row = ocr_extract_from_image(Image.open(file.name))
                source = "IMAGE"

            elif ext == ".pdf":
                row = extract_from_pdf(file.name)
                source = "PDF"

            else:
                errors.append(f"⚠️ {vendor_name}: Unsupported file type")
                continue

            row["vendor"] = vendor_name
            row["source"] = source
            rows.append(normalize(row))

        except Exception as e:
            errors.append(f"❌ {vendor_name}: {str(e)}")
            continue

    if not rows:
        error_msg = "\n".join(errors) if errors else "No valid data extracted."
        return None, None, f"❌ Failed to process files.\n\n{error_msg}"

    df = pd.DataFrame(rows)

    # Separate valid and invalid records
    valid_df = df[df["total_landed_cost"] != float("inf")].copy()
    invalid_df = df[df["total_landed_cost"] == float("inf")].copy()

    if valid_df.empty:
        error_msg = "\n".join(errors) if errors else "No valid vendor data found."
        return None, None, f"❌ No valid vendors.\n\n{error_msg}"

    # Rank vendors
    valid_df = valid_df.sort_values("total_landed_cost").reset_index(drop=True)
    valid_df["rank"] = valid_df.index + 1

    # Save CSV
    csv_path = os.path.join(tempfile.gettempdir(), "vendor_comparison_report.csv")
    valid_df.to_csv(csv_path, index=False)

    # Build summary
    summary = "🏆 VENDOR COMPARISON RESULT\n" + "="*50 + "\n\n"
    
    for _, r in valid_df.iterrows():
        summary += (
            f"#{int(r['rank'])} 🎯 {r['vendor']} ({r['source']})\n"
            f"  └─ Base Price: ₹{r['base_price']:,.0f}\n"
            f"  └─ GST ({r['gst_percent']:.0f}%): ₹{r['gst_amount']:,.2f}\n"
            f"  └─ Freight: ₹{r['freight']:,.0f}\n"
            f"  └─ Interest Cost: ₹{r['interest_cost']:,.2f}\n"
            f"  └─ 💰 TOTAL: ₹{r['total_landed_cost']:,.2f}\n"
            f"  └─ 📅 Delivery: {r['delivery_date']}\n\n"
        )

    summary += "="*50 + "\n"
    summary += f"✅ BEST VENDOR: {valid_df.iloc[0]['vendor']}\n"
    summary += f"💰 Best Price: ₹{valid_df.iloc[0]['total_landed_cost']:,.2f}"

    if invalid_df.shape[0] > 0:
        summary += f"\n\n⚠️ REJECTED VENDORS ({invalid_df.shape[0]}):\n"
        for _, r in invalid_df.iterrows():
            error_msg = r.get('validation_errors', 'Invalid data')
            summary += f"  • {r['vendor']}: {error_msg}\n"

    if errors:
        summary += f"\n\n📋 PROCESSING NOTES:\n"
        for err in errors:
            summary += f"  {err}\n"

    return valid_df[['rank', 'vendor', 'source', 'base_price', 'gst_amount', 'freight', 'interest_cost', 'total_landed_cost', 'delivery_date']], csv_path, summary

# -------------------------
# GRADIO UI
# -------------------------
with gr.Blocks(title="Vendor AI Comparison") as app:
    gr.Markdown(
        """
        # 🧠 Vendor-Based Quotation Comparison & Analysis
        
        **Upload vendor files** in any format (PNG, PDF, CSV, XLSX) and get instant cost comparison.
        
        - 🖼️ Images & PDFs are automatically scanned with OCR
        - 💾 CSV & Excel files are parsed directly
        - 💰 Automatic cost calculation with GST & interest
        - 📊 Instant vendor ranking
        """
    )
    
    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("### 📤 Upload Vendor Files\n*(Support: PNG, JPG, PDF, CSV, XLSX)*")
            upload = gr.File(
                file_types=[".csv", ".xlsx", ".png", ".jpg", ".jpeg", ".pdf"],
                file_count="multiple",
                label="Select Files"
            )
            
        with gr.Column(scale=1):
            gr.Markdown("### Action")
            btn = gr.Button("🔍 Compare Vendors", variant="primary", size="lg")
    
    with gr.Row():
        summary = gr.Textbox(
            label="🏆 Vendor Ranking Summary",
            lines=16,
            interactive=False,
            show_label=True,
            placeholder="Results will appear here..."
        )
    
    with gr.Row():
        table = gr.Dataframe(
            label="📊 Comparison Table",
            interactive=False
        )
    
    with gr.Row():
        download = gr.File(
            label="⬇️ Download CSV Report"
        )
    

    btn.click(
        process_files,
        inputs=[upload],
        outputs=[table, download, summary]
    )

if __name__ == "__main__":
    app.launch(share=False, theme="soft")
