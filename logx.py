from functions import *

files = [file for file in os.listdir(RUTA) if file.endswith(".jpg")]

for i in files:

    ruta = f"{RUTA}/{i}"

    pixels, imagen1 = PreparacionImgs(ruta)
    imagen2 = Graficos(pixels)

    k = MejorK(pixels)

    palette,modelo, frecuencia, orden,labels = Modelo(pixels, k)

    imagen3 = GraficoResultado(pixels, palette,modelo,frecuencia,orden,labels,k)


    # Convertir tus 3 figuras a imágenes
    img1_array = FigToImg(imagen1)
    img2_array = FigToImg(imagen2)
    img3_array = FigToImg(imagen3)

    
    # Crear figura combinada
    fig_final = plt.figure(figsize=(15, 12))

    # Grid de 3 filas, 1 columna
    ax1 = fig_final.add_subplot(3, 1, 1)
    ax1.imshow(img1_array)
    ax1.set_title('Preprocesamiento de Imágenes', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = fig_final.add_subplot(3, 1, 2)
    ax2.imshow(img2_array)
    ax2.set_title('Selección de k Óptimo', fontsize=14, fontweight='bold')
    ax2.axis('off')

    ax3 = fig_final.add_subplot(3, 1, 3)
    ax3.imshow(img3_array)
    ax3.set_title('Paleta de Colores', fontsize=14, fontweight='bold')
    ax3.axis('off')

    plt.tight_layout()
    plt.show()

