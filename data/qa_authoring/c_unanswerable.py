"""Type 3 - UNANSWERABLE: the answer is NOT in the corpus.
`scope`: out_of_corpus  -> the entity itself is absent (easy negative)
         missing_attr   -> the entity is in the corpus but the asked attribute is not (hard negative)
`absent_terms` are regexes proven (by scripts/02_build_qa.py) to occur nowhere in the corpus."""
def U(i, q, scope, absent, near=()):
    return {"id": f"una-{i:02d}", "type": "unanswerable", "question": q, "scope": scope,
            "gold_answer": "The documents do not contain this information.", "answer_keys": [],
            "absent_terms": absent, "near_docs": list(near)}

QA = [
 U(1, "What was the total cost of Japan's Hayabusa2 mission?", "out_of_corpus", ["Hayabusa"]),
 U(2, "When did India's Mangalyaan (Mars Orbiter Mission) enter orbit around Mars?", "out_of_corpus", ["Mangalyaan", "Mars Orbiter Mission"], ["mars"]),
 U(3, "When did the UAE's Hope probe (Al-Amal) arrive at Mars?", "out_of_corpus", ["Al-Amal", "Hope probe", "Emirates Mars"], ["mars"]),
 U(4, "What was the mass of NASA's Lucy spacecraft at launch?", "out_of_corpus", [r"\bLucy\b"]),
 U(5, "On what date was the Pioneer Venus Orbiter launched?", "out_of_corpus", ["Pioneer Venus"], ["venus"]),
 U(6, "On what date did the Philae lander touch down on comet 67P?", "out_of_corpus", ["Philae", "67P"], ["halley_s_comet"]),
 U(7, "What was the annual salary of the Apollo 11 astronauts?", "missing_attr", ["salary", "salaries"], ["apollo_11"]),
 U(8, "How much life-insurance premium did NASA pay for the Apollo 11 crew?", "missing_attr", ["insurance", "premium"], ["apollo_11"]),
 U(9, "How many toilets are installed on the International Space Station?", "missing_attr", ["toilet", "urine"], ["international_space_station"]),
 U(10, "What is the diameter of the drill bit used by the Perseverance rover?", "missing_attr", ["drill bit"], ["perseverance_rover"]),
 U(11, "Which brand of coffee machine was installed on the International Space Station?", "missing_attr", ["coffee", "pizza"], ["international_space_station"]),
 U(12, "What is Ganymede's orbital period around Jupiter?", "missing_attr", [r"Ganymede[^.\n]{0,100}orbital period", r"orbital period[^.\n]{0,100}Ganymede"], ["jupiter", "europa_moon"]),
 U(13, "How much does the Apollo 'Genesis Rock' sample weigh?", "missing_attr", ["Genesis Rock"], ["moon", "apollo_program"]),
 U(14, "What is the orbital period of Neptune's moon Proteus?", "missing_attr", ["Proteus"], ["neptune"]),
 U(15, "How much did a Space Shuttle external tank cost?", "missing_attr", [r"external tank[^.\n]{0,60}cost", r"cost[^.\n]{0,60}external tank"], ["space_shuttle"]),
 U(16, "When did Russia's Luna-25 lander crash into the Moon?", "out_of_corpus", ["Luna-25", "Luna 25"], ["moon"]),
 U(17, "What is the orbital period of comet Hale-Bopp?", "out_of_corpus", [r"Hale.Bopp"], ["halley_s_comet"]),
 U(18, "When was the SOHO solar observatory launched?", "out_of_corpus", ["SOHO", "Solar and Heliospheric"], ["sun"]),
 U(19, "Which wind tunnel was used to test the Space Shuttle's aerodynamics?", "missing_attr", ["wind tunnel"], ["space_shuttle"]),
 U(20, "When did NASA's Stardust spacecraft return its comet dust samples to Earth?", "out_of_corpus", ["Stardust"], ["halley_s_comet"]),
 U(21, "What was the launch date of China's Chang'e 5 lunar sample-return mission?", "out_of_corpus", [r"Chang.e.?5"], ["moon"]),
 U(22, "What was the mass of the Soviet Lunokhod 1 lunar rover?", "out_of_corpus", ["Lunokhod"], ["moon"]),
 U(23, "On what date did China's Shenzhou 5 carry the country's first astronaut into orbit?", "out_of_corpus", ["Shenzhou"], ["international_space_station"]),
 U(24, "How much does a single launch of SpaceX's Starship cost?", "missing_attr", [r"Starship[^.\n]{0,100}(price|cost)"], ["spacex_starship_spacecraft"]),
 U(25, "In which town was Neil Armstrong born?", "missing_attr", ["Wapakoneta", r"Armstrong[^.\n]{0,80}born", r"born[^.\n]{0,40}Armstrong"], ["apollo_11"]),
]
