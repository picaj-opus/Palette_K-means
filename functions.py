from config import *

def PreparacionImgs(filepath, scale=0.1, to_float=True):

    imgVer = mpimg.imread(filepath)

    img = cv2.imread(filepath)  
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    h, w = img.shape[:2]

    w = int(w * scale)
    h = int(h * scale)
    
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    # Convertir a formato LAB
    img = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    
    pixels = img.reshape(-1, 3)
    
    # Esto es para que k-means funcione mejor
    if to_float:
        pixels = np.float32(pixels)

    imgPeq = pixels.reshape(h, w, 3).astype(np.uint8)


    # Ver imagenes

    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # Mostrar imagen original
    axes[0].imshow(imgVer)
    axes[0].set_title('Imagen Original RGB', fontsize=18)
    axes[0].axis('off') 

    # Mostrar imagen redimensionada
    axes[1].imshow(imgPeq)
    axes[1].set_title('Imagen Redimensionada LAB', fontsize=18)
    axes[1].axis('off') 

    plt.tight_layout()
    #plt.show()
    plt.close()
    
    return pixels, fig

def Graficos(X, k_min=1, k_max=10):
    inertias = []
    scores = []
    k_values_scores = []  # Guardar los k para los que calculamos silhouette
    
    for i in range(k_min, k_max + 1):
        model_k = KMeans(n_clusters=i, max_iter=300, random_state=23)
        labels = model_k.fit_predict(X)
        
        inertias.append(model_k.inertia_)
        
        # Calcular silhouette solo para k >= 2 (necesita al menos 2 clusters)
        if i >= 2:
            try:
                score = silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=23)
                scores.append(score)
                k_values_scores.append(i)  # Guardamos el valor de k correspondiente
            except:
                scores.append(0)  # Valor por defecto en caso de error
                k_values_scores.append(i)
    
    # Crear figura con 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfico 1: Inercia (todos los k)
    ax1.plot(range(k_min, k_max + 1), inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Número de clusters (k)', fontsize=12)
    ax1.set_ylabel('Inercia', fontsize=12)
    ax1.set_title('Método del Codo', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Silhouette (solo k donde se calculó)
    if len(scores) > 0:
        ax2.plot(k_values_scores, scores, 'go-', linewidth=2, markersize=8)
        ax2.set_xlabel('Número de clusters (k)', fontsize=12)
        ax2.set_ylabel('Silhouette Score', fontsize=12)
        ax2.set_title('Coeficiente de Silueta', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
    plt.tight_layout()
    #plt.show()
    plt.close()

    return fig

def MejorK(pixeles,k_max=10,sample_size=10000,varMin=5,mejoraMin=0.25,random_state=23):

    # Se escoge como umbral de variación 5 ya que en el espacio LAB el canal 1 va desde 0 a 100 y el 2 y 3 de -128 a 127, quiero tener minimo mas de 5 unidades de diferencia en este espacio para considerar la imagen no monocromatica

    # Submuestreo
    if len(pixeles) > sample_size:
        idx = np.random.choice(len(pixeles), sample_size, replace=False)
        pix_sample = pixeles[idx]
    else:
        pix_sample = pixeles.copy()

    # Imagenes monocromáticas
    varianza = np.var(pix_sample, axis=0).mean()

    if varianza <= varMin:
        return 1

    inertias = []
    k_optimo = 1

    # Evaluación desde 1
    for k in range(1, k_max + 1):

        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            batch_size=1000,
            n_init="auto"
        )

        kmeans.fit(pix_sample)
        inertias.append(kmeans.inertia_)

        # Evaluar mejora marginal
        if k > 1:
            mejora = (inertias[-2] - inertias[-1]) / inertias[-2]

            if mejora < mejoraMin:
                break

        k_optimo = k

    return k_optimo

def Modelo (pixels,k,random_state=23):
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    labels = kmeans.fit_predict(pixels)

    centroids_lab = kmeans.cluster_centers_.astype(np.uint8)

    # Convertir a RGB
    centroids_lab = centroids_lab.reshape(-1, 1, 3)
    centroids_rgb = cv2.cvtColor(centroids_lab, cv2.COLOR_LAB2RGB)

    # Quitar dimensión extra
    centroids_rgb = centroids_rgb.reshape(-1, 3)

    # Calcular frecuencia
    counts = np.bincount(labels)

    # Ordenar por frecuencia
    sorted_idx = np.argsort(-counts)

    palette = centroids_rgb[sorted_idx]

    return palette,kmeans,counts,sorted_idx,labels

def GraficoResultado (pixels,palette, modelo, frecuencia, orden,labels,k):
    fig = plt.figure(figsize=(15, 5))

    # Subplot 1: Gráfico 3D optimizado
    ax1 = fig.add_subplot(131, projection='3d')

    # Tomar una muestra más pequeña (1000-2000 puntos es suficiente)
    sample_size = min(2000, len(pixels))  # Reducido a 2000 máx
    sample_idx = np.random.choice(len(pixels), sample_size, replace=False)
    pixels_sample = pixels[sample_idx]

    # Convertir la muestra a RGB de una vez (vectorizado)
    pixels_sample_rgb = cv2.cvtColor(
        pixels_sample.reshape(-1, 1, 3).astype(np.uint8), 
        cv2.COLOR_LAB2RGB
    ).reshape(-1, 3) / 255.0

    # 🔹 OPTIMIZACIÓN: Un solo scatter con todos los puntos
    ax1.scatter(
        pixels_sample[:, 0],  # Todos los L
        pixels_sample[:, 1],  # Todos los a
        pixels_sample[:, 2],  # Todos los b
        c=pixels_sample_rgb,  # Todos los colores de una vez
        alpha=0.3,
        s=5,
        rasterized=True  # Esto rasteriza los puntos para mejorar rendimiento
    )

    # Destacar los centroides (esto ya es rápido, pocos puntos)
    centroids_sample = modelo.cluster_centers_[orden]
    centroids_rgb_sample = palette / 255.0

    ax1.scatter(
        centroids_sample[:, 0],
        centroids_sample[:, 1], 
        centroids_sample[:, 2],
        c=centroids_rgb_sample,
        s=200,
        edgecolors='black',
        linewidth=2,
        label='Centroides')

    ax1.set_xlabel('Canal L', fontsize=10)
    ax1.set_ylabel('Canal a', fontsize=10)
    ax1.set_zlabel('Canal b', fontsize=10)
    ax1.set_title(f'Distribución LAB\n{k} clusters', fontsize=12)
    ax1.legend()

    # Subplot 2: Paleta ordenada
    ax2 = fig.add_subplot(132)
    ax2.imshow([palette])
    ax2.set_title('Paleta ordenada', fontsize=12)
    ax2.axis('off')

    # Subplot 3: Paleta con proporciones
    ax3 = fig.add_subplot(133)
    proporciones = frecuencia[orden] / len(labels)
    colores_hex = ['#%02x%02x%02x' % tuple(color) for color in palette]

    y_pos = np.arange(len(palette))
    ax3.barh(y_pos, proporciones, color=colores_hex, edgecolor='black')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f'Color {i+1}' for i in range(len(palette))])
    ax3.set_xlabel('Proporción')
    ax3.set_title('Distribución', fontsize=12)

    plt.tight_layout()
    #plt.show()
    plt.close()

    return fig

def FigToImg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    return mpimg.imread(buf)


