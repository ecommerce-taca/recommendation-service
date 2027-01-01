from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from datetime import UTC, datetime

import httpx
import redis.asyncio as aioredis
from elasticsearch import AsyncElasticsearch

from app.ml.embedder import TextEmbedder
from app.storage.es_repo import ElasticsearchRepo
from app.storage.redis_repo import RedisRepo

EXTRA_CATALOG_SPECS = [
    (
        "cat-fashion-men",
        "Thời trang Nam",
        "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=400&auto=format&fit=crop&q=80",
        [
            ("Áo Polo Nam Coolmate Excool Chống Nắng", 249000),
            ("Quần Jeans Nam Slimfit Routine Xanh Đậm", 549000),
            ("Áo Sơ Mi Nam Oxford Owen Trắng Công Sở", 420000),
            ("Áo Khoác Bomber Nam Dù 2 Lớp Yody", 599000),
            ("Giày Sneaker Nam Biti's Hunter Street", 899000),
            ("Quần Kaki Nam Dáng Suông Aristino", 495000),
            ("Áo Thun Nam Cotton Compact Uniqlo", 290000),
            ("Thắt Lưng Da Bò Nam Khóa Tự Động Laforce", 650000),
            ("Ví Da Nam Đứng Toma Da Thật", 450000),
            ("Áo Hoodie Nam Nỉ Bông Oversize Local Brand", 389000),
            ("Quần Short Nam Thể Thao Co Giãn 4 Chiều", 199000),
            ("Giày Tây Da Nam Derby Công Sở Pedro", 1490000),
            ("Áo Len Cổ Lọ Nam Giữ Nhiệt Canifa", 429000),
            ("Balo Laptop Nam Chống Nước Mikkor 15.6 inch", 790000),
            ("Kính Mát Nam Phân Cực Chống UV400 Gentle", 520000),
            ("Áo Vest Blazer Nam Hàn Quốc Cao Cấp", 1290000),
            ("Quần Jogger Nam Kaki Túi Hộp Streetwear", 349000),
            ("Mũ Lưỡi Trai Nam MLB New York Yankees", 690000),
            ("Áo Khoác Phao Nam Siêu Nhẹ Chống Gió", 850000),
            ("Đồng Hồ Nam Dây Da Casio MTP-V002", 950000),
            ("Áo Thun Polo Nam Pique Lacoste Style", 350000),
            ("Quần Âu Nam Co Giãn Không Nhăn Biluxury", 520000),
            ("Áo Khoác Denim Nam Wash Bụi Cá Tính", 680000),
            ("Giày Lười Nam Da Lộn Thời Trang", 720000),
            ("Áo Sơ Mi Nam Linen Thoáng Mát Mùa Hè", 380000),
            ("Bộ Đồ Mặc Nhà Nam Cotton Mềm Mại", 299000),
            ("Túi Đeo Chéo Nam Canvas Chống Thấm", 310000),
            ("Áo Khoác Gió Nam Thể Thao 2 Mặt", 490000),
            ("Quần Baggy Nam Jeans Rách Nhẹ Trẻ Trung", 460000),
            ("Tất Cổ Cao Nam Kháng Khuẩn Combo 5 Đôi", 129000),
            ("Áo Ba Lỗ Tập Gym Nam Thoáng Khí", 159000),
            ("Dép Quai Ngang Nam Đế Đúc Êm Chân", 220000),
        ],
    ),
    (
        "cat-fashion-women",
        "Thời trang Nữ",
        "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=400&auto=format&fit=crop&q=80",
        [
            ("Đầm Maxi Hoa Nhí Voan Tơ Dạo Phố", 459000),
            ("Áo Blazer Nữ Dáng Suông Công Sở Thanh Lịch", 690000),
            ("Chân Váy Xếp Ly Dài Cạp Cao Hàn Quốc", 320000),
            ("Túi Xách Nữ Đeo Chéo Charles & Keith Mini", 1390000),
            ("Áo Len Cardigan Nữ Mỏng Nhẹ Mùa Thu", 289000),
            ("Quần Ống Rộng Nữ Cạp Cao Hack Dáng", 349000),
            ("Giày Cao Gót Nữ Mũi Nhọn 5cm Da Mềm", 490000),
            ("Áo Sơ Mi Nữ Lụa Tơ Tằm Cổ Nơ", 395000),
            ("Váy Babydoll Nữ Cotton Trắng Tinh Khôi", 310000),
            ("Áo Khoác Trench Coat Nữ Kaki Dáng Dài", 980000),
            ("Quần Jeans Nữ Ống Đứng Lưng Cao", 449000),
            ("Giày Búp Bê Nữ Đế Bệt Da Bóng", 380000),
            ("Áo Thun Nữ Croptop Ribbed Co Giãn", 189000),
            ("Set Bộ Công Sở Nữ Áo Kiểu Quần Tây", 750000),
            ("Túi Tote Nữ Vải Canvas In Chữ Tối Giản", 195000),
            ("Khăn Choàng Lụa Nữ Họa Tiết Vintage", 210000),
            ("Đầm Bodycon Nữ Dự Tiệc Sang Trọng", 620000),
            ("Áo Khoác Len Tweed Nữ Phối Cúc Ngọc", 780000),
            ("Quần Legging Nữ Nâng Mông Co Giãn", 229000),
            ("Sandal Nữ Quai Mảnh Đế Xuồng Nhẹ", 360000),
            ("Áo Kiểu Nữ Tay Phồng Cổ Vuông", 279000),
            ("Váy Yếm Jeans Nữ Năng Động Cá Tính", 410000),
            ("Đồ Ngủ Pijama Nữ Lụa Satin Cao Cấp", 329000),
            ("Bông Tai Bạc 925 Nữ Đính Đá Swarovski", 290000),
            ("Kính Râm Nữ Mắt Mèo Chống Tia UV", 340000),
            ("Áo Khoác Phao Nữ Dáng Ngắn Siêu Ấm", 790000),
            ("Chân Váy Chữ A Nữ Kaki Có Quần Trong", 249000),
            ("Giày Thể Thao Nữ Đế Độ 4cm Trắng Kem", 590000),
            ("Túi Kẹp Nách Nữ Da PU Sang Chảnh", 420000),
            ("Áo Giữ Nhiệt Nữ Cổ 3 Phân Heattech", 219000),
            ("Váy Midi Nữ Dáng Xòe Dự Tiệc Nhẹ", 530000),
            ("Thắt Lưng Nữ Bản Nhỏ Khóa Vàng Cổ Điển", 179000),
        ],
    ),
    (
        "cat-beauty",
        "Mỹ phẩm & Làm đẹp",
        "https://images.unsplash.com/photo-1596462502278-27bfdc403348?w=400&auto=format&fit=crop&q=80",
        [
            ("Kem Chống Nắng La Roche-Posay Anthelios UVmune 400", 435000),
            ("Nước Tẩy Trang Bioderma Sensibio H2O 500ml", 415000),
            ("Serum Vitamin C Garnier Bright Complete 30ml", 249000),
            ("Sữa Rửa Mặt CeraVe Foaming Cleanser 236ml", 325000),
            ("Son Kem Lì 3CE Velvet Lip Tint Màu Taupe", 285000),
            ("Kem Dưỡng Ẩm Neutrogena Hydro Boost Water Gel", 345000),
            ("Toner Hoa Cúc Kiehl's Calendula Herbal 250ml", 1050000),
            ("Phấn Nước Cushion Laneige Neo Matte SPF42", 790000),
            ("Serum B5 La Roche-Posay Hyalu B5 Phục Hồi Da", 890000),
            ("Mặt Nạ Ngủ Môi Laneige Lip Sleeping Mask Berry", 360000),
            ("Dầu Gội Phục Hồi Tóc Tsubaki Premium Repair", 219000),
            ("Kem Dưỡng Mắt Estee Lauder Advanced Night Repair", 1450000),
            ("Tẩy Tế Bào Chết Hóa Học Paula's Choice BHA 2%", 740000),
            ("Nước Hoa Nữ Dior Miss Dior Blooming Bouquet 50ml", 2650000),
            ("Sữa Tắm Dưỡng Ẩm Dove Deeply Nourishing 900g", 185000),
            ("Son Dưỡng Có Màu Dior Addict Lip Glow 001", 890000),
            ("Kem Nền Maybelline Fit Me Matte Poreless", 215000),
            ("Mascara Kiss Me Heroine Make Long & Curl", 295000),
            ("Bông Tẩy Trang Silcot Cao Cấp Hộp 82 Miếng", 45000),
            ("Xịt Khoáng Avene Thermal Spring Water 300ml", 310000),
            ("Tinh Chất Dưỡng Tóc Moroccanoil Treatment 100ml", 920000),
            ("Kem Dưỡng Trắng Da Body Vaseline Gluta-Hya", 149000),
            ("Chì Kẻ Mày Innisfree Auto Eyebrow Pencil", 95000),
            ("Phấn Phủ Kiềm Dầu Innisfree No Sebum Mineral", 145000),
            ("Sữa Rửa Mặt Senka Perfect Whip Collagen", 105000),
            ("Serum Niacinamide 10% The Ordinary 30ml", 220000),
            ("Nước Hoa Nam Bleu de Chanel EDP 100ml", 3450000),
            ("Kem Đánh Răng Trắng Răng Marvis Classic Mint", 195000),
            ("Mặt Nạ Giấy Naruko Tràm Trà Kiểm Soát Dầu (Hộp 8)", 199000),
            ("Dầu Tẩy Trang Shu Uemura Ultime8 150ml", 1150000),
            ("Bảng Phấn Mắt Romand Better Than Palette 10 Ô", 389000),
            ("Kem Chống Nắng Anessa Perfect UV Milk 60ml", 525000),
        ],
    ),
    (
        "cat-books",
        "Sách & Văn phòng phẩm",
        "https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=400&auto=format&fit=crop&q=80",
        [
            ("Sách Nhà Giả Kim - Paulo Coelho (Tái Bản Mới)", 79000),
            ("Sách Đắc Nhân Tâm - Dale Carnegie (Bìa Cứng)", 109000),
            ("Sách Atomic Habits - Thay Đổi Tí Hon Hiệu Quả Bất Ngờ", 165000),
            ("Sách Tư Duy Nhanh Và Chậm - Daniel Kahneman", 225000),
            ("Sách Sapiens: Lược Sử Loài Người - Yuval Noah Harari", 249000),
            ("Sách Clean Code - Mã Sạch Và Con Đường Lập Trình", 315000),
            ("Sách Designing Data-Intensive Applications (Bản Tiếng Việt)", 385000),
            ("Sách Cây Cam Ngọt Của Tôi - José Mauro", 98000),
            ("Sách Tâm Lý Học Về Tiền - Morgan Housel", 159000),
            ("Sách Muôn Kiếp Nhân Sinh - Nguyên Phong", 148000),
            ("Sổ Tay Bìa Da A5 Giấy Kem Chống Lóa 200 Trang", 85000),
            ("Bút Máy Lamy Safari Ngòi F Chính Hãng Đức", 690000),
            ("Bộ Bút Highlight Pastel Mildliner Zebra 5 Màu", 135000),
            ("Giá Đỡ Sách Đọc Bàn Học Gỗ Tự Nhiên Gấp Gọn", 195000),
            ("Đèn Bàn Học Chống Cận Taotronics LED Cảm Ứng", 490000),
            ("Máy Tính Khoa Học Casio FX-580VN X Chính Hãng", 685000),
            ("Sách 7 Thói Quen Hiệu Quả - Stephen R. Covey", 175000),
            ("Sách Cha Giàu Cha Nghèo - Robert Kiyosaki", 129000),
            ("Sách Rừng Na Uy - Haruki Murakami", 135000),
            ("Sách Hệ Thống Phân Tán & Kiến Trúc Microservices", 295000),
            ("Bút Gel Muji 0.5mm Mực Đen Combo 10 Cây", 180000),
            ("Bảng Kế Hoạch Tuần Mica Để Bàn Kèm Bút", 145000),
            ("Sách Deep Work - Làm Ra Làm, Chơi Ra Chơi", 139000),
            ("Sách Hoàng Tử Bé - Antoine de Saint-Exupéry", 68000),
            ("Sách Từ Tốt Đến Vĩ Đại - Jim Collins", 169000),
            ("Balo Học Sinh Chống Gù Lưng Siêu Nhẹ", 420000),
            ("Tập Vở Kẻ Ngang Campus 120 Trang Lốc 5 Cuốn", 75000),
            ("Sách Đọc Vị Bất Kỳ Ai - David J. Lieberman", 115000),
            ("Sách Ikigai - Bí Mật Sống Trường Thọ Của Người Nhật", 95000),
            ("Hộp Bút Vải Canvas Đa Ngăn Dung Tích Lớn", 69000),
            ("Sách Khởi Nghiệp Tinh Gọn - Eric Ries", 155000),
            ("Bộ Bút Chì Màu Faber-Castell 36 Màu Classic", 245000),
        ],
    ),
    (
        "cat-sports",
        "Thể thao & Dã ngoại",
        "https://images.unsplash.com/photo-1517836357463-d25dfeac3438?w=400&auto=format&fit=crop&q=80",
        [
            ("Giày Chạy Bộ Nike Pegasus 41 Nam Nữ", 2890000),
            ("Thảm Tập Yoga TPE 2 Lớp 8mm Chống Trượt", 295000),
            ("Đồng Hồ Thể Thao Garmin Forerunner 165 GPS", 5990000),
            ("Vợt Cầu Lông Yonex Astrox 77 Play Chính Hãng", 1350000),
            ("Bình Nước Giữ Nhiệt LocknLock Energetic 550ml", 329000),
            ("Lều Cắm Trại Tự Bung 4 Người Naturehike Chống Mưa", 1850000),
            ("Bóng Đá Động Lực UHV 2.07 Số 5 Tiêu Chuẩn FIFA", 480000),
            ("Dây Nhảy Thể Lực Lõi Thép Bạc Đạn Tốc Độ Cao", 145000),
            ("Tạ Tay Bọc Cao Su Hex Dumbbell 5kg (1 Cặp)", 420000),
            ("Vợt Pickleball Carbon Fiber T700 Kèm 2 Bóng", 990000),
            ("Ghế Xếp Dã Ngoại Naturehike Khung Nhôm Siêu Nhẹ", 540000),
            ("Kính Bơi Speedo Biofuse 2.0 Chống Sương Mù", 495000),
            ("Giày Chạy Bộ Adidas Adizero SL2 Siêu Nhẹ", 2450000),
            ("Balo Leo Núi Trekking 40L Chống Thấm Decathlon", 890000),
            ("Găng Tay Tập Gym Da Lộn Quấn Cổ Tay Chống Chai", 165000),
            ("Con Lăn Tập Bụng AB Wheel 4 Bánh Tự Hồi Lực", 259000),
            ("Đèn Pin Đội Đầu Cắm Trại Siêu Sáng Sạc USB-C", 230000),
            ("Bộ Dây Kháng Lực Mini Band Tập Mông 5 Mức", 179000),
            ("Xe Đạp Địa Hình Thể Thao Giant Rincon 2 2026", 8490000),
            ("Mũ Bảo Hiểm Xe Đạp Thể Thao Siêu Nhẹ Thoáng Khí", 410000),
            ("Áo Đá Bóng Thể Thao Vải Mè Thoáng Khí", 185000),
            ("Bàn Xếp Gọn Cắm Trại Nhôm Cuộn Siêu Bền", 650000),
            ("Túi Ngủ Dã Ngoại Giữ Ấm Gọn Nhẹ 1.2kg", 480000),
            ("Con Lăn Giãn Cơ Foam Roller Massage Phục Hồi", 220000),
            ("Xà Đơn Gắn Cửa Không Cần Khoan Chịu Lực 200kg", 310000),
            ("Vớ Chạy Bộ Chống Phồng Rộp Compressport", 240000),
            ("Quần Short Chạy Bộ 2 Lớp Có Túi Đựng Điện Thoại", 269000),
            ("Túi Trống Thể Thao Nike Brasilia 41L", 790000),
            ("Bơm Xe Đạp Mini Hợp Kim Nhôm Có Đồng Hồ Áp Suất", 215000),
            ("Đai Chạy Bộ Đựng Nước Và Điện Thoại Chống Rung", 189000),
            ("Vợt Tennis Wilson Clash 100 V2", 3850000),
            ("Bóng Rổ Molten BG4500 Da PU Số 7", 890000),
        ],
    ),
]


async def seed_all() -> dict:
    es_url = os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    rec_index = os.getenv("ELASTICSEARCH_INDEX", "taca_rec_items_v1")
    catalog_url = os.getenv("CATALOG_API_URL", "http://127.0.0.1:8888/api/v1/products")

    es = AsyncElasticsearch(hosts=[es_url])
    r = aioredis.from_url(redis_url, decode_responses=True)
    es_repo = ElasticsearchRepo(es, rec_index)
    redis_repo = RedisRepo(r)
    embedder = TextEmbedder()

    if await es.indices.exists(index=rec_index):
        await es.indices.delete(index=rec_index)
    await es_repo.ensure_index()

    for pattern in ("rec:item:feat:*", "rec:trending:*", "rec:cooccur:*", "rec:sku:bit:*"):
        keys = await r.keys(pattern)
        if keys:
            await r.delete(*keys)
    await r.delete("rec:stock:bitmap")

    # 1. Pull real 43 products from live Taca Catalog API
    live_items: list[dict] = []
    async with httpx.AsyncClient(timeout=15) as client:
        for page in range(1, 5):
            resp = await client.get(catalog_url, params={"page": page, "size": 50})
            if resp.status_code != 200:
                break
            payload = resp.json().get("data")
            batch = payload if isinstance(payload, list) else (payload or {}).get("items", [])
            if not batch:
                break
            live_items.extend(batch)
            if len(batch) < 50:
                break

    by_category: dict[str, list[dict]] = defaultdict(list)
    bit_idx = 0

    async def index_one(item: dict) -> None:
        nonlocal bit_idx
        bit_idx += 1
        sku_id = item["sku_id"]
        cat_id = item["category_id"]
        text = f"{item['title']} {item['shop_name']} category_{cat_id} category_{cat_id}".strip()
        vec = embedder.embed(text)
        vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)

        await es_repo.upsert_item({
            "sku_id": sku_id,
            "product_id": item["product_id"],
            "shop_id": item["shop_id"],
            "category_id": cat_id,
            "title": item["title"],
            "image_url": item["image_url"],
            "price_vnd": int(item["price_vnd"]),
            "original_price_vnd": int(item["original_price_vnd"]),
            "discount_pct": float(item["discount_pct"]),
            "rating_avg": float(item["rating_avg"]),
            "in_stock": item["in_stock"],
            "status": "ACTIVE",
            "embedding": vec_list,
            "updated_at": datetime.now(UTC).isoformat(),
        })
        await redis_repo.upsert_item_features(sku_id, {
            "product_id": item["product_id"],
            "shop_id": item["shop_id"],
            "category_id": cat_id,
            "title": item["title"],
            "image_url": item["image_url"],
            "price_vnd": str(int(item["price_vnd"])),
            "original_price_vnd": str(int(item["original_price_vnd"])),
            "discount_pct": str(item["discount_pct"]),
            "rating_avg": str(item["rating_avg"]),
            "ctr_7d": str(item["ctr_7d"]),
            "cvr_7d": str(item["cvr_7d"]),
        })
        await redis_repo.set_sku_stock(sku_id, bit_idx, in_stock=item["in_stock"])
        real_boost = 6.0 if item.get("is_real_catalog") else 0.0
        trend_score = float(12.0 + real_boost + item["rating_avg"] * 2.0 + (bit_idx % 9))
        await redis_repo.add_trending("global", sku_id, score=trend_score)
        await redis_repo.add_trending(f"cat:{cat_id}", sku_id, score=trend_score)
        by_category[cat_id].append(item)

    # Index 43 real catalog products
    for src in live_items:
        pid = str(src.get("product_id") or src.get("id"))
        shop_obj = src.get("shop") if isinstance(src.get("shop"), dict) else {}
        price_obj = src.get("price") if isinstance(src.get("price"), dict) else {}
        rating_obj = src.get("rating_summary") if isinstance(src.get("rating_summary"), dict) else {}
        cover = src.get("cover_media") if isinstance(src.get("cover_media"), dict) else {}
        stock_obj = src.get("stock_display") if isinstance(src.get("stock_display"), dict) else {}
        sale_p = float(price_obj.get("sale_price") or price_obj.get("base_price") or 199000)
        base_p = float(price_obj.get("base_price") or sale_p)
        await index_one({
            "sku_id": str(src.get("default_sku_id") or src.get("sku_id") or f"sku-{pid}"),
            "product_id": pid,
            "shop_id": str(shop_obj.get("shop_id") or "shop-official"),
            "shop_name": str(shop_obj.get("name") or "Taca Mall"),
            "category_id": str(src.get("primary_category_id") or "cat-general"),
            "title": str(src.get("title") or pid),
            "image_url": str(cover.get("url") or ""),
            "price_vnd": int(sale_p),
            "original_price_vnd": int(base_p),
            "discount_pct": round(max(0.0, (base_p - sale_p) / base_p * 100.0), 1) if base_p > sale_p else 0.0,
            "rating_avg": float(rating_obj.get("avg") or 4.7),
            "in_stock": str(stock_obj.get("status", "IN_STOCK")).upper() != "OUT_OF_STOCK",
            "ctr_7d": 0.055,
            "cvr_7d": 0.028,
            "is_real_catalog": True,
        })

    # Index 160 additional diverse products across 5 new categories (total = 203 products across 10 categories!)
    for cat_id, cat_label, img_url, rows in EXTRA_CATALOG_SPECS:
        for i, (title, price) in enumerate(rows, start=1):
            pid = f"seed-{cat_id}-{i:03d}"
            sku_id = f"sku-{pid}"
            shop_id = f"shop-{cat_id}-{(i % 6) + 1}"
            disc = float([0, 5, 10, 15, 20][i % 5])
            orig = int(price / (1.0 - disc / 100.0)) if disc > 0 else price
            t_low = title.lower()
            picked_img = img_url
            if any(k in t_low for k in ("lều", "túi ngủ", "bàn xếp", "ghế xếp", "cắm trại", "dã ngoại")):
                picked_img = "https://images.unsplash.com/photo-1504280390367-361c6d9f38f4?w=480&auto=format&fit=crop&q=80"
            elif "quần" in t_low:
                picked_img = "https://images.unsplash.com/photo-1541099649105-f69ad21f3246?w=480&auto=format&fit=crop&q=80"
            elif "balo" in t_low or "túi trống" in t_low:
                picked_img = "https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=480&auto=format&fit=crop&q=80"
            elif "ví da" in t_low or t_low.startswith("ví "):
                picked_img = "https://images.unsplash.com/photo-1627123424574-724758594e93?w=480&auto=format&fit=crop&q=80"
            elif "thắt lưng" in t_low:
                picked_img = "https://images.unsplash.com/photo-1624222247344-550fb60583dc?w=480&auto=format&fit=crop&q=80"
            elif "túi tote" in t_low:
                picked_img = "https://images.unsplash.com/photo-1590874103328-eac38a683ce7?w=480&auto=format&fit=crop&q=80"
            elif "túi" in t_low:
                picked_img = "https://images.unsplash.com/photo-1548036328-c9fa89d128fa?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("giày cao gót", "giày búp bê", "sandal")):
                picked_img = "https://images.unsplash.com/photo-1543163521-1bf539c55dd2?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("giày tây", "giày lười")):
                picked_img = "https://images.unsplash.com/photo-1614252369475-531eba835eb1?w=480&auto=format&fit=crop&q=80"
            elif "chạy bộ" in t_low:
                picked_img = "https://images.unsplash.com/photo-1595950653106-6c9ebd614d3a?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("giày", "sneaker", "dép", "tất", "vớ")):
                picked_img = "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=480&auto=format&fit=crop&q=80"
            elif "đồng hồ" in t_low:
                picked_img = "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=480&auto=format&fit=crop&q=80"
            elif "kính" in t_low:
                picked_img = "https://images.unsplash.com/photo-1511499767150-a48a237f0083?w=480&auto=format&fit=crop&q=80"
            elif "mũ lưỡi trai" in t_low:
                picked_img = "https://images.unsplash.com/photo-1588850561407-ed78c282e89b?w=480&auto=format&fit=crop&q=80"
            elif "bông tai" in t_low:
                picked_img = "https://images.unsplash.com/photo-1535632066927-ab7c9ab60908?w=480&auto=format&fit=crop&q=80"
            elif "khăn" in t_low:
                picked_img = "https://images.unsplash.com/photo-1601924994987-69e26d50dc26?w=480&auto=format&fit=crop&q=80"
            elif "nước hoa" in t_low:
                picked_img = "https://images.unsplash.com/photo-1541643600914-78b084683601?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("son ", "phấn", "mascara", "kẻ mày", "kẻ mắt", "bảng phấn")):
                picked_img = "https://images.unsplash.com/photo-1586495777744-4413f21062fa?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("serum", "kem", "tẩy trang", "sữa rửa", "toner", "mặt nạ", "xịt khoáng", "tinh chất", "dầu gội", "sữa tắm", "tẩy tế bào")):
                picked_img = "https://images.unsplash.com/photo-1620916566398-39f1143ab7be?w=480&auto=format&fit=crop&q=80"
            elif "đèn bàn" in t_low:
                picked_img = "https://images.unsplash.com/photo-1507473885765-e6ed057f782c?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("sổ tay", "tập vở")):
                picked_img = "https://images.unsplash.com/photo-1531346878377-a5be20888e57?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("bút", "bảng kế hoạch", "máy tính", "giá đỡ")):
                picked_img = "https://images.unsplash.com/photo-1583485088034-697b5bc54ccd?w=480&auto=format&fit=crop&q=80"
            elif "sách" in t_low:
                picked_img = "https://images.unsplash.com/photo-1512820790803-83ca734da794?w=480&auto=format&fit=crop&q=80"
            elif "xe đạp" in t_low:
                picked_img = "https://images.unsplash.com/photo-1532298229144-0ec0c57515c7?w=480&auto=format&fit=crop&q=80"
            elif "thảm yoga" in t_low:
                picked_img = "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=480&auto=format&fit=crop&q=80"
            elif "vợt" in t_low:
                picked_img = "https://images.unsplash.com/photo-1554068865-24cecd4e34b8?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("bóng đá", "bóng rổ", "đá bóng")):
                picked_img = "https://images.unsplash.com/photo-1575361204480-aadea25e6e68?w=480&auto=format&fit=crop&q=80"
            elif "bình nước" in t_low:
                picked_img = "https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("tạ tay", "tập gym", "tập bụng", "xà đơn", "dây nhảy", "kháng lực", "foam roller", "con lăn")):
                picked_img = "https://images.unsplash.com/photo-1583454110551-21f2fa2afe61?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("váy", "đầm")):
                picked_img = "https://images.unsplash.com/photo-1595777457583-95e059d581b8?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("áo khoác", "blazer", "hoodie", "vest", "cardigan", "tweed", "áo len")):
                picked_img = "https://images.unsplash.com/photo-1539533018447-63fcce2678e3?w=480&auto=format&fit=crop&q=80" if "nữ" in t_low else "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=480&auto=format&fit=crop&q=80"
            elif "áo sơ mi" in t_low:
                picked_img = "https://images.unsplash.com/photo-1564257631407-4deb1f99d992?w=480&auto=format&fit=crop&q=80" if "nữ" in t_low else "https://images.unsplash.com/photo-1602810318383-e386cc2a3ccf?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("pijama", "áo kiểu", "croptop", "set bộ", "áo giữ nhiệt")):
                picked_img = "https://images.unsplash.com/photo-1564257631407-4deb1f99d992?w=480&auto=format&fit=crop&q=80"
            elif any(k in t_low for k in ("áo polo", "áo thun", "áo ba lỗ", "đồ mặc nhà")):
                picked_img = "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=480&auto=format&fit=crop&q=80"
            await index_one({
                "sku_id": sku_id,
                "product_id": pid,
                "shop_id": shop_id,
                "shop_name": f"Taca {cat_label} Store {(i % 6) + 1}",
                "category_id": cat_id,
                "title": title,
                "image_url": picked_img,
                "price_vnd": price,
                "original_price_vnd": orig,
                "discount_pct": disc,
                "rating_avg": round(4.4 + (i % 6) * 0.1, 1),
                "in_stock": True,
                "ctr_7d": round(0.04 + (i % 5) * 0.008, 4),
                "cvr_7d": round(0.02 + (i % 4) * 0.005, 4),
            })

    # Build strong intra-category co-occurrence graph across all 10 categories
    for cat_id, cat_items in by_category.items():
        skus = [x["sku_id"] for x in cat_items]
        for i, s1 in enumerate(skus):
            for s2 in skus[i + 1 : i + 9]:
                await redis_repo.increment_cooccurrence(s1, s2, 3.0)

    await es.indices.refresh(index=rec_index)
    await es.close()
    await r.aclose()

    summary = {
        "total_products": bit_idx,
        "live_catalog_products": len(live_items),
        "extra_seeded_products": bit_idx - len(live_items),
        "total_categories": len(by_category),
        "categories": {k: len(v) for k, v in by_category.items()},
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(asyncio.run(seed_all()), ensure_ascii=False, indent=2))
