
# Mika - A Genshin Impact map extractor

<p align="center"> <img src="https://github.com/user-attachments/assets/debc059f-08c0-443b-86dc-3f9dc5f955a7" alt="Alt text" width="400"> </p>

#### Genshin impact has a large map of all the regions in the game, yet the only place people can find a high resolution map outside of the game is through the Appsample interactive map. This repo contains scripts that download the entire map at the highest resolution provided by appsample, then provides an optional upscaler using Waifu-2x


## To run:

    python .\mika.py --output teyvat_latest.png

Since some parts of the map are low resolution, an upscaler can be used, and is included here. It uses settings designed for art, and usually sharpens lines at the cost of ~100mb more in the final image.

To upscale:

    python .\upscale.py --waifu2x-exe .\waifu2x-ncnn-vulkan-20250915-windows\waifu2x-ncnn-vulkan.exe

Note: Appsample uses tiles for their maps. That means that a large portion of space is needed to make the final image. This is usually 5GB, so make sure to have that space available!
