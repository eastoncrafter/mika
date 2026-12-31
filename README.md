# Mika - An Appsample map extractor
Scripts built to extract and publish the latest high resolution map available from https://genshin-impact-map.appsample.com/ (With optional upscaling)

To run:

Replace the title url with any tile from the network requests tab of the interactive map.
(Note: The url is repeatable, as e.x. v72-rc1 breaksdown as genshin's patch 7.2)
python .\gidownloader2.py --output teyvat_latest.png --tile-url https://game-cdn.appsample.com/gim/map-teyvat/v72-rc1/11/tile-1_1.jpg

To upscale, just pass the exe as a flag to upscaleng.py
python .\upscaleng.py --waifu2x-exe .\waifu2x-ncnn-vulkan-20250915-windows\waifu2x-ncnn-vulkan.exe