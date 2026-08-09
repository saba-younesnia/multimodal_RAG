"""
Image Extractor Module

Extracts images from PDF files with filtering and storage support.
"""

import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from PIL import Image
import io
import hashlib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ExtractedImage:
    """Data class for storing metadata about an extracted image."""
    image_id: str  # Unique hash identifier
    page_number: int
    image_index: int  # Image index on the page
    width: int
    height: int
    format: str  # jpeg, png, etc.
    size_bytes: int
    file_path: Optional[Path] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # (x0, y0, x1, y1)


class ImageExtractor:
    """
    Extracts images from PDF files with configurable filtering.

    Features:
    - Extract all images from a PDF
    - Filter images by size to remove logos and icons
    - Remove duplicate images using hashes
    - Save images using standardized filenames
    - Extract image metadata such as position, dimensions, and format
    """

    def __init__(
        self,
        min_width: int = 100,
        min_height: int = 100,
        max_width: int = 5000,
        max_height: int = 5000,
        output_dir: str = "data/extracted_images",
        save_images: bool = True,
        image_format: str = "PNG"
    ):
        """
        Args:
            min_width: Minimum image width in pixels, used to filter small icons.
            min_height: Minimum image height in pixels.
            max_width: Maximum image width in pixels, used to filter oversized images.
            max_height: Maximum image height in pixels.
            output_dir: Directory where extracted images are saved.
            save_images: Whether extracted images should be saved.
            image_format: Output image format (PNG, JPEG).
        """
        self.min_width = min_width
        self.min_height = min_height
        self.max_width = max_width
        self.max_height = max_height
        self.output_dir = Path(output_dir)
        self.save_images = save_images
        self.image_format = image_format.upper()

        # Create the output directory when image saving is enabled
        if self.save_images:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # Track image hashes to identify duplicates
        self._seen_hashes = set()

    def extract_from_pdf(self, pdf_path: str) -> List[ExtractedImage]:
        """
        Extract all images from a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            A list of extracted images.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Extracting images from: {pdf_path.name}")

        extracted_images = []
        doc = fitz.open(pdf_path)

        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_images = self._extract_from_page(
                    page,
                    page_num,
                    pdf_path.stem
                )
                extracted_images.extend(page_images)

            logger.info(
                f"Extracted {len(extracted_images)} images from "
                f"{len(doc)} pages"
            )

        finally:
            doc.close()

        return extracted_images

    def _extract_from_page(
        self,
        page: fitz.Page,
        page_num: int,
        pdf_name: str
    ) -> List[ExtractedImage]:
        """Extract images from a single page."""
        extracted = []

        # Get the list of images embedded in the page
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            try:
                # Extract image information
                xref = img_info[0]  # reference number
                base_image = page.parent.extract_image(xref)

                if not base_image:
                    continue

                image_bytes = base_image["image"]
                image_ext = base_image["ext"]

                # Convert to PIL Image for processing
                pil_image = Image.open(io.BytesIO(image_bytes))
                width, height = pil_image.size

                # Filter images based on dimensions
                if not self._is_valid_size(width, height):
                    logger.debug(
                        f"Skipping image {img_index} on page {page_num}: "
                        f"size {width}x{height}"
                    )
                    continue

                # Calculate a hash to identify duplicate images
                image_hash = self._calculate_hash(image_bytes)

                # Check whether the image has already been processed
                if image_hash in self._seen_hashes:
                    logger.debug(
                        f"Skipping duplicate image {img_index} on page {page_num}"
                    )
                    continue

                self._seen_hashes.add(image_hash)

                # Extract the image position on the page (bounding box)
                bbox = self._get_image_bbox(page, xref)

                # Save the image
                file_path = None
                if self.save_images:
                    file_path = self._save_image(
                        pil_image,
                        pdf_name,
                        page_num,
                        img_index,
                        image_hash
                    )

                # Create the ExtractedImage object
                extracted_image = ExtractedImage(
                    image_id=image_hash,
                    page_number=page_num + 1,  # 1-indexed
                    image_index=img_index,
                    width=width,
                    height=height,
                    format=image_ext,
                    size_bytes=len(image_bytes),
                    file_path=file_path,
                    bbox=bbox
                )

                extracted.append(extracted_image)

            except Exception as e:
                logger.error(
                    f"Error extracting image {img_index} from page {page_num}: {e}"
                )
                continue

        return extracted

    def _is_valid_size(self, width: int, height: int) -> bool:
        """Check whether the image dimensions are within the allowed range."""
        return (
            self.min_width <= width <= self.max_width and
            self.min_height <= height <= self.max_height
        )

    def _calculate_hash(self, image_bytes: bytes) -> str:
        """Calculate a hash used to identify duplicate images."""
        return hashlib.md5(image_bytes).hexdigest()

    def _get_image_bbox(
        self,
        page: fitz.Page,
        xref: int
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Extract the image position on the page (bounding box).

        Returns:
            (x0, y0, x1, y1) or None
        """
        try:
            # Find the image position on the page
            image_rects = page.get_image_rects(xref)
            if image_rects:
                rect = image_rects[0]  # First position
                return (rect.x0, rect.y0, rect.x1, rect.y1)
        except Exception as e:
            logger.debug(f"Could not get bbox for xref {xref}: {e}")

        return None

    def _save_image(
        self,
        pil_image: Image.Image,
        pdf_name: str,
        page_num: int,
        img_index: int,
        image_hash: str
    ) -> Path:
        """
        Save an image using a standardized filename.

        Format: {pdf_name}_p{page}_img{index}_{hash[:8]}.{format}
        Example: paper_p05_img02_a3f5b8c1.png
        """
        filename = (
            f"{pdf_name}_p{page_num+1:03d}_img{img_index:02d}_"
            f"{image_hash[:8]}.{self.image_format.lower()}"
        )

        file_path = self.output_dir / filename

        # Convert CMYK to RGB because PNG does not support CMYK
        if pil_image.mode == "CMYK":
            pil_image = pil_image.convert("RGB")

        # Convert RGBA to RGB for JPEG
        if self.image_format == "JPEG" and pil_image.mode == "RGBA":
            pil_image = pil_image.convert("RGB")

        pil_image.save(file_path, format=self.image_format)
        logger.debug(f"Saved image: {filename}")

        return file_path

    def reset_duplicate_tracking(self):
        """Reset duplicate image tracking before processing a new PDF."""
        self._seen_hashes.clear()

    def get_statistics(self, images: List[ExtractedImage]) -> Dict:
        """
        Calculate statistics for the extracted images.

        Returns:
            A dictionary containing extraction statistics.
        """
        if not images:
            return {
                "total_images": 0,
                "total_size_mb": 0,
                "avg_width": 0,
                "avg_height": 0,
                "formats": {}
            }

        total_size = sum(img.size_bytes for img in images)
        avg_width = sum(img.width for img in images) / len(images)
        avg_height = sum(img.height for img in images) / len(images)

        # Count images by format
        formats = {}
        for img in images:
            formats[img.format] = formats.get(img.format, 0) + 1

        return {
            "total_images": len(images),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "avg_width": round(avg_width, 1),
            "avg_height": round(avg_height, 1),
            "formats": formats,
            "pages_with_images": len(set(img.page_number for img in images))
        }


# Example usage
if __name__ == "__main__":
    # Create the extractor
    extractor = ImageExtractor(
        min_width=150,
        min_height=150,
        output_dir="data/extracted_images",
        save_images=True,
        image_format="PNG"
    )

    # Extract images from a PDF
    pdf_path = "data/raw_pdfs/sample.pdf"

    try:
        images = extractor.extract_from_pdf(pdf_path)

        # Display statistics
        stats = extractor.get_statistics(images)
        print("\n=== Image Extraction Statistics ===")
        print(f"Total images: {stats['total_images']}")
        print(f"Total size: {stats['total_size_mb']} MB")
        print(f"Average dimensions: {stats['avg_width']}x{stats['avg_height']}")
        print(f"Formats: {stats['formats']}")
        print(f"Pages with images: {stats['pages_with_images']}")

        # Display details for each image
        print("\n=== Extracted Images ===")
        for img in images[:5]:  # Display the first 5 images
            print(f"Page {img.page_number}, Image {img.image_index}: "
                  f"{img.width}x{img.height} ({img.format})")
            if img.file_path:
                print(f"  Saved to: {img.file_path}")

    except Exception as e:
        print(f"Error: {e}")