// One paper per observed ID. Keep both the original author and projected profile.
MATCH (a:Author {scope:'focus3155'})-[w:AUTHORED]->(p:Paper {scope:'focus3155'})
WHERE w.observed_orcid='0000-0002-9777-9676'
RETURN w.profile_id AS profile, collect(DISTINCT a.id) AS original,
       count(DISTINCT p) AS papers, collect(DISTINCT p.title) AS titles;

// ROR snapshot differences. This does not imply a historical affiliation was wrong.
MATCH (a:Organization {scope:'focus3155'})-[:PART_OF]->(p:Organization {scope:'focus3155'})
WHERE a.ror_check <> 'confirmed'
RETURN a.name, p.name, a.ror_check, a.ror_parents, a.ror_url;

// Full texts restricted to Focus3155.
MATCH (p:Paper {scope:'focus3155'})
WHERE p.fulltext_url IS NOT NULL
RETURN p.fulltext_format, count(p), sum(size(coalesce(p.author_keywords,[])));
