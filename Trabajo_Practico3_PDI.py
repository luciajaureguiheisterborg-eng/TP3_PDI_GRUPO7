import cv2
import numpy as np

def detectar_frame_estatico(video_path, umbral_mov=1000):

    """
    Detecta el frame del video donde los dados quedan estáticos.
    Parámetros:
        video_path (str)
        umbral_mov: Cantidad mínima de píxeles cambiantes para considerar movimiento.
    Retorna:
        frame_estatico (np.ndarray | None): Frame donde los dados están quietos.
        id_estatico (int | None): Índice del frame estático detectado.
    """
    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))   
    start_frame_id = int(total_frames * 0.10)
   
    ret, prev = cap.read()
        
    prev_gris = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    frame_estatico = None
    id_estatico = None
    id = 0
    
    frames_estaticos = 5 
    contador_frames_estaticos = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dif = cv2.absdiff(gris, prev_gris)
        _, th = cv2.threshold(dif, 40, 255, cv2.THRESH_BINARY)

        movimiento = np.sum(th) / 255

        if id >= start_frame_id:  
            
            if movimiento < umbral_mov:

                if frame_estatico is None:
                    frame_estatico = frame.copy()
                    id_estatico = id
                contador_frames_estaticos += 1
        
                if contador_frames_estaticos >= frames_estaticos:
                    break 
            else:
               
                contador_frames_estaticos = 0
                frame_estatico = None

        prev_gris = gris
        id += 1

    cap.release()
    return frame_estatico, id_estatico

def segmentar_dados(frame):

    """
    Segmenta los dados presentes en el frame estático.
    Parámetros:
        frame (np.ndarray): Imagen BGR del frame estático.
    Retorna:
        dados (list[tuple[int, int, int, int]])
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (7, 7), 0) 
    
    th = cv2.adaptiveThreshold(blur, 255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21, 5)
   
    kernel = np.ones((15, 15), np.uint8)
    img_cierre = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    contornos, _ = cv2.findContours(img_cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
 
    dados = []
    for c in contornos: 
        x, y, w, h = cv2.boundingRect(c) 
        area = w * h 

        if not (1000 < area < 1000000):
            continue

        aspect_ratio = w / float(h) 
        if aspect_ratio < 0.50 or aspect_ratio > 4.5:
            continue  

        dados.append((x, y, w, h))

    return dados

def contar_puntos(frame, dados):

    """
    Cuenta los puntos de cada dado usando detección de círculos.
    Parámetros:
        frame (np.ndarray)
        dados (list[tuple[int, int, int, int]]): Bounding boxes detectados.
    Retorna:
        resultados (list[dict])
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resultados = []
    id_dado = 1

    _, _, _, h_max = dados[0]  
    radio_max_inicial = int(h_max * 0.3) 
    
    rango_radio = range(radio_max_inicial, 2, -1) 

    for (x, y, w, h) in dados:

        recorte = gris[y:y+h, x:x+w]
        recorte_blur_base = cv2.GaussianBlur(recorte, (9, 9), 0)

        _, recorte_inv = cv2.threshold(recorte_blur_base, 80, 255, cv2.THRESH_BINARY_INV)
        rec_blur = cv2.GaussianBlur(recorte_inv, (5, 5), 0)

        mejor_valor = 0

        for radio_actual in rango_radio:
            circulos = cv2.HoughCircles(rec_blur,cv2.HOUGH_GRADIENT,dp=1.2,minDist=5,param1=15,param2=20, minRadius=radio_actual - 2, maxRadius=radio_actual + 2)
            valor_actual = 0 

            if circulos is not None:
                valor_actual = len(circulos[0])
            
            if valor_actual > mejor_valor and valor_actual <= 6:
                mejor_valor = valor_actual

        if mejor_valor == 0:
            continue  
   
        resultados.append({ "id": id_dado, "bbox": (x, y, w, h), "valor": mejor_valor})

        id_dado += 1

    return resultados


def generar_video_salida(video_path, salida_path, id_estatico, datos):

    """
    Genera un video agregando bounding boxes, puntos y suma total desde el frame estático.
    Parámetros:
        video_path (str)
        salida_path (str)
        id_estatico (int)
        datos (list[dict])
    Retorna: None
    """
    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
   
    out = cv2.VideoWriter(salida_path,cv2.VideoWriter_fourcc(*'mp4v'),fps,(ancho, alto))

    frame_id = 0
    suma_total = sum(d['valor'] for d in datos)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id >= id_estatico:
            
            cv2.putText(frame, f"SUMA TOTAL: {suma_total}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) , 3)

            for d in datos:
                x, y, w, h = d["bbox"]
                val = d["valor"]
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                
                cv2.putText(frame, f"Valor: {val}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) , 2)
               
        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()
    print(f" Video generado: {salida_path}")

nro_videos = 4
for i in range(1, nro_videos + 1):
    video = f"tirada_{i}.mp4"
    salida = f"salida_tirada_{i}.mp4"

    frame_estatico, id_quieto = detectar_frame_estatico(video)

    dados = segmentar_dados(frame_estatico)
    
    resultados = contar_puntos(frame_estatico, dados)
    
    valores_detectados = [d['valor'] for d in resultados]
    print(f"Valores detectados en el video n° {i}: {valores_detectados}")
    
    generar_video_salida(video, salida, id_quieto, resultados)