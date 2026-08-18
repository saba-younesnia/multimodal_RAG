import os
import sys
import pytest
import numpy as np
import torch
from PIL import Image
from unittest.mock import patch, MagicMock

# اضافه کردن مسیر روت پروژه برای دسترسی به ماژول‌ها
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ایمپورت صحیح کلاس با توجه به ساختار پروژه
from src.vectorization.image_embedder import ImageEmbedder

@pytest.fixture
def dummy_image_folder(tmp_path):
    """ایجاد یک پوشه موقت با ۳ تصویر تست"""
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(3):
        img_path = folder / f"dummy_{i}.png"
        Image.new('RGB', (10, 10)).save(img_path)
    return str(folder)

@pytest.fixture
def dummy_image_path(tmp_path):
    """ایجاد یک تصویر تست تکی"""
    img_path = tmp_path / "dummy.png"
    Image.new('RGB', (10, 10)).save(img_path)
    return str(img_path)

@pytest.fixture
@patch('src.embeddings.image_embedder.CLIPProcessor')
@patch('src.embeddings.image_embedder.CLIPModel')
def mock_embedder(mock_clip_model, mock_clip_processor):
    """ایجاد یک نمونه از ImageEmbedder با مدل‌های ماک شده"""
    embedder = ImageEmbedder()
    embedder.model = MagicMock()
    embedder.processor = MagicMock()
    # تنظیم مقادیر پیش‌فرض برای متدهای مدل
    embedder.model.get_image_features.return_value = torch.rand((1, 512))
    embedder.model.get_text_features.return_value = torch.rand((1, 512))
    return embedder

def test_initialization(mock_embedder):
    """تست مقداردهی اولیه کلاس"""
    assert mock_embedder is not None
    assert mock_embedder.model is not None
    assert mock_embedder.processor is not None

def test_get_embedding_valid_image(mock_embedder, dummy_image_path):
    """تست استخراج امبدینگ برای تصویر معتبر"""
    embedding = mock_embedder.get_embedding(dummy_image_path)
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (512,)

def test_get_embedding_invalid_image(mock_embedder):
    """تست مدیریت خطا برای تصویر نامعتبر"""
    with pytest.raises(FileNotFoundError):
        mock_embedder.get_embedding("non_existent_image.png")

def test_get_embeddings_batch(mock_embedder, dummy_image_folder):
    """تست پردازش دسته‌ای تصاویر"""
    image_paths = [os.path.join(dummy_image_folder, f) for f in os.listdir(dummy_image_folder)]
    
    # شبیه‌سازی خروجی مدل متناسب با سایز بچ (۳ تصویر)
    mock_embedder.model.get_image_features.return_value = torch.rand((len(image_paths), 512))
    
    embeddings = mock_embedder.get_embeddings_batch(image_paths)
    
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (3, 512)

@patch.object(ImageEmbedder, 'get_embedding')
def test_find_similar_images_with_image(mock_get_embedding, mock_embedder, dummy_image_path, dummy_image_folder):
    """تست الگوریتم جستجو با تصویر"""
    mock_get_embedding.side_effect = lambda path: np.random.rand(512)
    
    results = mock_embedder.find_similar_images(dummy_image_path, dummy_image_folder, top_k=2)
    
    assert isinstance(results, list)
    assert len(results) == 2
    
    # بررسی خروجی به شکل تاپل `(image_path, similarity)`
    assert isinstance(results[0][0], str)
    assert isinstance(results[0][1], float)
    
    # بررسی مرتب‌سازی نزولی بر اساس میزان شباهت (ایندکس 1 در تاپل)
    assert results[0][1] >= results[1][1]

@patch.object(ImageEmbedder, 'find_similar_images')
def test_search_by_text(mock_find_similar, mock_embedder, dummy_image_folder):
    """تست عملکرد متد search_by_text"""
    # شبیه‌سازی خروجی تابع اصلی به شکل تاپل
    mock_find_similar.return_value = [("test.png", 0.9)]
    
    results = mock_embedder.search_by_text("query", dummy_image_folder, top_k=3)
    
    # بررسی فراخوانی صحیح تابع با آرگومان‌های موقعیتی
    mock_find_similar.assert_called_once_with("query", dummy_image_folder, 3, is_text_query=True)
    assert results == [("test.png", 0.9)]
