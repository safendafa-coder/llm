import numpy as np
import torch
import geopandas as gpd
from shapely.geometry import Point

def describe_koppen_climate(code: str) -> str:
    """Köppen 气候代码 → 简要自然语言描述"""
    koppen_descriptions = {
        'Af':'Tropical rainforest climate with high rainfall year-round',
        'Am':'Tropical monsoon climate with a short dry season and intense rainfall',
        'As':'Tropical savanna climate with dry summers',
        'Aw':'Tropical savanna climate with dry winters',
        'BSh':'Hot semi-arid climate, typically found in tropical steppe regions with high temperatures and low rainfall',
        'BSk':'Cold semi-arid climate, usually located in mid-latitude drylands',
        'BWh':'Hot desert climate with extremely high temperatures and minimal rainfall',
        'BWk':'Cold desert climate with arid conditions and colder winters',
        'Cfa':'Humid subtropical climate with hot summers and no dry season',
        'Cfb':'Marine west coast climate with mild temperatures and consistent rainfall',
        'Cfc':'Cool oceanic climate with short summers and steady precipitation',
        'Csa':'Mediterranean climate with hot, dry summers and mild, wet winters',
        'Csb':'Mediterranean climate with warm summers and dry conditions',
        'Csc':'Rare Mediterranean climate with cold summers',
        'Cwa':'Subtropical monsoon climate with dry winters and hot summers',
        'Cwb':'Subtropical highland climate with dry winters and mild summers',
        'Cwc':'Subtropical highland climate with cold summers and dry winters',
        'Dfa':'Humid continental climate with hot summers and cold winters',
        'Dfb':'Humid continental climate with warm summers and snowy winters',
        'Dfc':'Subarctic climate with very cold winters and short summers',
        'Dfd':'Extremely cold subarctic climate with harsh winters',
        'Dsa':'Mediterranean-influenced continental climate with dry summers and hot winters',
        'Dsb':'Dry summer continental climate with mild temperatures',
        'Dsc':'Dry summer subarctic climate with cold summers',
        'Dwa':'Humid continental climate with dry winters and hot summers',
        'Dwb':'Humid continental climate with dry winters and warm summers',
        'Dwc':'Subarctic climate with dry winters and cool summers',
        'Dwd':'Extremely cold, dry-winter subarctic climate',
        'ET':'Tundra climate with very short growing season and low temperatures',
        'EF':'Ice cap climate with permanent ice and no vegetation'
    }
    return koppen_descriptions.get(code, "Unknown Köppen Climate")

def process_weather_codes_fast(weather_codes, mask):
    """将天气代码映射为文本描述（批处理），不依赖预测目标掩码。"""
    WEATHER_CODE_MAP = {
        0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",
        45:"Fog",48:"Depositing rime fog",51:"Light drizzle",53:"Moderate drizzle",
        55:"Dense drizzle",56:"Freezing drizzle",57:"Dense freezing drizzle",
        61:"Slight rain",63:"Moderate rain",65:"Heavy rain",66:"Freezing rain",
        67:"Heavy freezing rain",71:"Slight snow",73:"Moderate snow",75:"Heavy snow",
        77:"Snow grains",80:"Slight rain showers",81:"Moderate rain showers",
        82:"Violent rain showers",85:"Slight snow showers",86:"Heavy snow showers",
        95:"Thunderstorm",96:"Thunderstorm with hail",99:"Severe thunderstorm with hail"
    }
    weather_codes = np.asarray(weather_codes)  # [B, T]
    result = []
    for row in weather_codes:
        result.append([WEATHER_CODE_MAP.get(int(code), "Unknown") for code in row])
    return result

def get_ipcc_climate_descriptions(latlon_tensor: torch.Tensor, ipcc_regions: gpd.GeoDataFrame):
    """根据经纬度查找 IPCC 区域并返回简短描述"""
    region_descriptions = {
        "GIC":"Frozen tundra, icy coasts, short cool summers.",
        "EAN":"East Antarctic ice sheet, coldest polar desert.",
        "WAN":"Marine-based glaciers, warming-sensitive, ice thinning.",
        "ARO":"Frozen ocean, shrinking summer ice, polar night.",
        "NWN":"Alaskan wilderness, permafrost, subarctic cold winters.",
        "NEN":"Boreal forests, Canadian shield, snowy long winters.",
        "WNA":"Rocky Mountains, alpine peaks, heavy winter snowfall.",
        "CNA":"Great Plains, dry summers, frequent tornado activity.",
        "ENA":"Humid summers, nor'easter storms, mixed deciduous forest.",
        "NCA":"Mexican plateau, semi-arid zones, tropical transitions.",
        "SCA":"Mountain tropics, cloud forests, frequent summer rains.",
        "CAR":"Tropical islands, hurricanes, coral reef systems.",
        "NWS":"Northern Andes, wet summers, dry cool winters.",
        "NSA":"Amazon basin, humid, dense forests, biodiversity hotspot.",
        "NES":"Warm Atlantic coast, tropical climate, humid summers.",
        "SAM":"Pantanal wetlands, monsoonal rains, seasonal flooding.",
        "SWS":"Atacama Desert, driest place, extreme arid conditions.",
        "SES":"Pampas grasslands, temperate zone, fertile black soils.",
        "SSA":"Patagonian steppe, strong winds, glacial fjords.",
        "NEU":"Scandinavian fjords, long summer days, northern lights.",
        "WCE":"Oceanic climate, mild wet winters, cloudy skies.",
        "EEU":"Continental steppe, hot summers, snowy cold winters.",
        "MED":"Dry hot summers, olive groves, Mediterranean breezes.",
        "SAH":"Sahara Desert, extreme heat, sand dunes dominate.",
        "WAF":"Sahel belt, semi-arid, drought-prone transitional zone.",
        "CAF":"Congo basin rainforest, hot, humid, year-round rain.",
        "NEAF":"Horn of Africa, arid, recurring drought conditions.",
        "SEAF":"Great Rift Valley, lakes, diverse microclimates, tectonic.",
        "WSAF":"Namib coast, fog deserts, dry unique ecosystems.",
        "ESAF":"Savanna grasslands, wet-dry seasons, wildlife migrations.",
        "MDG":"Tropical island, cyclones, biodiversity, unique species.",
        "RAR":"Russian Arctic, permafrost, extreme cold, long nights.",
        "WSB":"Taiga forest, Siberian cold, harsh continental winters.",
        "ESB":"Lena basin, coldest towns, vast snow cover.",
        "RFE":"Volcanic peninsula, seismic zone, Pacific typhoons.",
        "WCA":"Central Asia steppe, dry plains, oil regions.",
        "ECA":"Mongolian plateau, nomadic life, windy dry steppe.",
        "TIB":"High altitude plateau, glaciers, low oxygen levels.",
        "EAS":"Monsoon rains, typhoons, dense population, rice farming.",
        "ARP":"Deserts, oil fields, extreme heat, sandstorms frequent.",
        "SAS":"Himalayan foothills, heavy monsoon, flooding risk.",
        "SEA":"Tropical archipelago, marine heatwaves, coral reef stress.",
        "NAU":"Outback deserts, sparse rain, extreme summer heat.",
        "CAU":"Barrier Reef, tropical cyclones, coastal ecosystems thrive.",
        "EAU":"Eucalyptus forests, urban coasts, bushfire-prone summers.",
        "SAU":"Southern coasts, wine valleys, cool rainy winters.",
        "NZ":"Alpine ranges, fjords, cool maritime wet climate.",
        "NPO":"North Pacific, fishing zones, intense storm paths.",
        "EPO":"El Niño center, warm pool, coral bleaching events.",
        "SPO":"Circumpolar waters, icebergs, strong oceanic currents.",
        "NAO":"Gulf Stream, Atlantic storms, European climate control.",
        "EAO":"Tropical Atlantic, trade winds, Sahara dust transport.",
        "SAO":"Upwelling zone, Benguela Current, foggy rich fisheries.",
        "ARS":"Arabian Sea, monsoonal winds, regional cyclone activity.",
        "BOB":"Cyclone hotspot, warm waters, heavy monsoon rains.",
        "EIO":"Indian Ocean Dipole, marine heatwaves, coral impacts.",
        "SIO":"Biodiverse basin, island chains, strong trade currents.",
        "SOO":"Furious Fifties, strongest winds, Antarctic circumpolar current."
    }

    pts = latlon_tensor.detach().cpu().numpy()
    out = []
    for lat, lon in pts:
        p = Point(lon, lat)
        desc = "Climate data available"
        for _, region in ipcc_regions.iterrows():
            if region['geometry'].contains(p):
                acronym = region.get('Acronym', None)
                if acronym is not None:
                    desc = region_descriptions.get(acronym, "Climate data available")
                break
        out.append(desc)
    return out
