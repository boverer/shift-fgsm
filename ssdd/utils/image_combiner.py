from PIL import Image


def combine_three_images(image1_path, image2_path, image3_path, output_path):
    # 打开图片
    image1 = Image.open(image1_path)
    image2 = Image.open(image2_path)
    image3 = Image.open(image3_path)

    # 获取图片尺寸
    images = [image1, image2, image3]
    widths, heights = zip(*(img.size for img in images))

    # 统一图片高度
    new_height = min(heights)
    scaled_images = []

    for img in images:
        aspect_ratio = img.width / img.height
        new_width = int(new_height * aspect_ratio)
        scaled_images.append(img.resize((new_width, new_height), Image.Resampling.LANCZOS))

    # 计算合并图片的总宽度
    total_width = sum(img.width for img in scaled_images)

    # 创建新的空白图片
    combined_image = Image.new('RGB', (total_width, new_height))

    # 将三张图片粘贴到新的空白图片上
    x_offset = 0
    for img in scaled_images:
        combined_image.paste(img, (x_offset, 0))
        x_offset += img.width

    # 保存合并后的图片
    combined_image.save(output_path)
    print(f"合并后的图片已保存为: {output_path}")


# 使用示例
combine_three_images(r'C:\Users\Administrator\Desktop\data\F1.png', r'C:\Users\Administrator\Desktop\data\pre.png',
                     r'C:\Users\Administrator\Desktop\data\recall.png',
                     r'C:\Users\Administrator\Desktop\data\combined_image.png')
