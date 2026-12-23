"""Descarga NSRDB (NREL, GOES Aggregated PSM v4, 30 min, 4 km) para Monteria, 2005-2023.

Uso (en el ThinkPad, dentro de esta carpeta):
    1. Pide una API key gratuita en https://developer.nlr.gov/signup/  (el dominio antiguo developer.nrel.gov ya no resuelve)  (llega al correo).
    2. Guarda la key en un archivo  nrel_key.txt  en esta carpeta (una sola linea), o en la variable
       de entorno NREL_API_KEY. NO la pegues en el chat ni la pongas en GitHub.
    3. python bajar_nsrdb_monteria.py tu_correo@uniandes.edu.co
Salida: nsrdb_monteria_AAAA.csv (un archivo por anio) en esta carpeta. ~19 descargas, unos minutos.
Si una descarga falla, vuelve a correr el script: salta los anios ya bajados.
"""
import os, sys, time, urllib.request, urllib.parse

LAT, LON = 8.759, -75.874
YEARS = range(2005, 2024)
ATTR = 'ghi,dni,dhi,air_temperature,wind_speed,surface_albedo,solar_zenith_angle'
HERE = os.path.dirname(os.path.abspath(__file__))
BASES = ['https://developer.nlr.gov/api/nsrdb/v2/solar/nsrdb-GOES-aggregated-v4-0-0-download.csv',
         'https://developer.nrel.gov/api/nsrdb/v2/solar/nsrdb-GOES-aggregated-v4-0-0-download.csv']

def key():
    k = os.environ.get('NREL_API_KEY')
    f = os.path.join(HERE, 'nrel_key.txt')
    if not k and os.path.exists(f): k = open(f).read().strip()
    if not k: sys.exit('Falta la API key: crea nrel_key.txt o la variable NREL_API_KEY')
    return k

def main():
    if len(sys.argv) < 2: sys.exit('Uso: python bajar_nsrdb_monteria.py tu_correo')
    email, k = sys.argv[1], key()
    for y in YEARS:
        out = os.path.join(HERE, f'nsrdb_monteria_{y}.csv')
        if os.path.exists(out) and os.path.getsize(out) > 100000: print(y, 'ya existe'); continue
        q = dict(api_key=k, wkt=f'POINT({LON} {LAT})', names=str(y), interval='30', utc='true', leap_day='true',
                 attributes=ATTR, email=email, full_name='Paulo De Oliveira', affiliation='Universidad de los Andes',
                 reason='research', mailing_list='false')
        for base in BASES:
            try:
                with urllib.request.urlopen(base + '?' + urllib.parse.urlencode(q), timeout=180) as r: data = r.read()
                if data[:6] in (b'Source', b'"Sourc') or b'GHI' in data[:2000]:
                    open(out, 'wb').write(data); print(y, 'ok', len(data)//1024, 'kB'); break
                print(y, 'respuesta inesperada de', base, data[:200])
            except Exception as e:
                print(y, 'error en', base, str(e)[:200])
        time.sleep(2)            # el API admite 1 solicitud cada ~2 s
    print('Listo. Deja los CSV en esta carpeta y avisa.')

if __name__ == '__main__':
    main()
