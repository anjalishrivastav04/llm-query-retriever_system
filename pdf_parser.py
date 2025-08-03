import fitz  # PyMuPDF
import os

def extract_text_from_pdf(pdf_path):
    """Extracts and returns clean text from a PDF file."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"{pdf_path} does not exist")

    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()

    return text.strip()

# Example usage
if __name__ == "__main__":
    sample_pdf = "sample.pdf"  # Replace with your actual PDF file
    extracted_text = extract_text_from_pdf(sample_pdf)
    print(extracted_text[:1000])  # Show first 1000 characters
