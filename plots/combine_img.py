import os
from PIL import Image

def combine_subject_xai_batch(root_path):
    # 取得 root_path 下所有的受試者資料夾 (過濾掉不是目錄的文件)
    subjects = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    
    bands = ['All', 'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    
    for subject_id in subjects:
        xai_dir = os.path.join(root_path, subject_id, 'xai')
        
        # 檢查 xai 資料夾是否存在
        if not os.path.exists(xai_dir):
            continue
            
        # 透過搜尋所有 _psd.png 結尾的檔案來決定有哪些模型
        # 例如找到 EEGNet_psd.png，則 model_name 為 EEGNet
        models = [f.replace('_psd.png', '') for f in os.listdir(xai_dir) if f.endswith('_psd.png')]
        
        if not models:
            print(f"受試者 {subject_id} 的 xai 資料夾中找不到 PSD 檔案，跳過。")
            continue

        for model_name in models:
            try:
                # 1. 讀取 6 個頻段的 Topo 圖
                topo_images = []
                missing_band = False
                for band in bands:
                    img_path = os.path.join(root_path, subject_id, 'xai', f"{model_name}_topo_{band.lower()}.png")
                    if os.path.exists(img_path):
                        topo_images.append(Image.open(img_path))
                    else:
                        # 如果是 Case Study 以外的人，可能沒跑全頻段，這裡做個紀錄
                        missing_band = True
                
                if not topo_images:
                    continue

                # 2. 讀取 PSD 圖
                psd_path = os.path.join(xai_dir, f"{model_name}_psd.png")
                psd_img = Image.open(psd_path)

                # 3. 處理第一列 (Topo Maps 橫向拼接)
                topo_height = 300 
                resized_topos = []
                for img in topo_images:
                    w = int(img.size[0] * (topo_height / img.size[1]))
                    resized_topos.append(img.resize((w, topo_height), Image.Resampling.LANCZOS))
                
                topo_row_width = sum(img.size[0] for img in resized_topos)
                topo_row = Image.new('RGB', (topo_row_width, topo_height), (255, 255, 255))
                
                x_offset = 0
                for img in resized_topos:
                    topo_row.paste(img, (x_offset, 0))
                    x_offset += img.size[0]

                # 4. 處理第二列 (PSD 縮放到跟第一列一樣寬)
                psd_w = topo_row_width
                psd_h = int(psd_img.size[1] * (psd_w / psd_img.size[0]))
                psd_resized = psd_img.resize((psd_w, psd_h), Image.Resampling.LANCZOS)

                # 5. 合併兩列
                final_width = topo_row_width
                final_height = topo_height + psd_h + 10
                combined_img = Image.new('RGB', (final_width, final_height), (255, 255, 255))
                
                combined_img.paste(topo_row, (0, 0))
                combined_img.paste(psd_resized, (0, topo_height + 10))

                # 6. 儲存結果到原受試者的 xai 資料夾
                output_filename = f"{subject_id}_{model_name}_combined_report.png"
                save_path = os.path.join(xai_dir, output_filename)
                combined_img.save(save_path)
                print(f"成功！受試者: {subject_id} | 模型: {model_name} -> {output_filename}")

            except Exception as e:
                print(f"處理受試者 {subject_id} 模型 {model_name} 時發生錯誤: {e}")

# --- 執行 ---
# 使用你提供的伺服器路徑
root_path = r"/mnt/left/home/2024/poshiang/ADHD/DeepLearning/checkpoints_results/DeepLearning_Ready/ADHD_SOFT_EXE_DANCE_DEFAULT/All"
combine_subject_xai_batch(root_path)