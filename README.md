# NLP Midterm Pack

โครงสร้าง:
```
nlp_midterm_pack/
  ├─ midterm_data/           # ไฟล์ .txt ตัวอย่าง (ปรับ/แทนที่ด้วยไฟล์อาจารย์ได้)
  ├─ main.py                 # สคริปต์หลัก (อ่าน txt → regex → preprocess → TF‑IDF → similarity → bar chart)
  ├─ requirements.txt        # ไลบรารีที่ใช้
  └─ outputs/                # (จะถูกสร้างอัตโนมัติ) ที่เซฟกราฟ
```

## การติดตั้ง (ใช้เน็ตช่วงแรกตามเงื่อนไขสอบ)
```bash
pip install -r requirements.txt
```
(ถ้าเปิดโหมด stopwords/lemmatize สำหรับอังกฤษ ให้ดาวน์โหลด NLTK data ก่อน)
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## การรันพื้นฐาน
```bash
python main.py --data_dir midterm_data
```

## เปิดโหมด stopwords + lemmatization (อังกฤษ)
```bash
python main.py --data_dir midterm_data --use_stopwords
```

## เปลี่ยนเอกสารอ้างอิงสำหรับกราฟ (anchor index)
```bash
python main.py --data_dir midterm_data --anchor 0
```

> ถ้าอาจารย์ให้โฟลเดอร์ชื่ออื่น เช่น `exam_txt/` ให้ใช้ `--data_dir exam_txt`