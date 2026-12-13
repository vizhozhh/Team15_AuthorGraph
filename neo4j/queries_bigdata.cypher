// Run in Neo4j Browser. All counts refer to this immutable scope.
:param scope => 'btl-v2-bigdata-20261210-860527a6';

// Counts by entity and relationship type.
MATCH (n:ScopedResearchEntity {kgScope:$scope})
RETURN n.type AS entity_type, count(*) AS nodes ORDER BY nodes DESC;

MATCH (a:ScopedResearchEntity {kgScope:$scope})-[r]->(b:ScopedResearchEntity {kgScope:$scope})
WHERE r.kgScope=$scope
RETURN type(r) AS relationship_type, count(*) AS edges ORDER BY edges DESC;

// Papers by venue and year.
MATCH (p:ScopedPaper {kgScope:$scope})
RETURN p.venue AS venue,p.year AS year,count(*) AS papers ORDER BY venue,year;

// Draw a small slice of the coauthor network. Each pair is stored once.
MATCH (a:ScopedAuthor {kgScope:$scope})-[r:SCOPED_COAUTHOR_WITH]->(b:ScopedAuthor {kgScope:$scope})
RETURN a,r,b LIMIT 200;

// Rank authors; exclude local unresolved mentions from person rankings.
MATCH (a:ScopedAuthor {kgScope:$scope})-[r:SCOPED_COAUTHOR_WITH]-(b:ScopedAuthor {kgScope:$scope})
WHERE a.identity_status <> 'unresolved_local_mention' AND b.identity_status <> 'unresolved_local_mention'
RETURN a.name AS author,a.kgId AS author_id,count(r) AS collaborators,sum(r.weight) AS weighted_degree
ORDER BY weighted_degree DESC LIMIT 20;

// Author--paper--institution, keeping the affiliation's actual paper context.
MATCH (a:ScopedAuthor {kgScope:$scope})-[w:SCOPED_AUTHORED]->(p:ScopedPaper {kgScope:$scope}),
      (a)-[f:SCOPED_AFFILIATED_WITH]->(o:ScopedOrganization {kgScope:$scope})
WHERE p.kgId IN f.paper_ids
RETURN a.name AS author,p.title AS paper,p.year AS year,o.name AS organization,f.evidence_id AS evidence LIMIT 50;

// Internal citations and their evidence.
MATCH (p:ScopedPaper {kgScope:$scope})-[r:SCOPED_CITES_PAPER]->(q:ScopedPaper {kgScope:$scope})
RETURN p.title AS citing,q.title AS cited,r.evidence_id AS evidence LIMIT 30;

// Provider topics. Topic assignment is not a coauthor edge.
MATCH (p:ScopedPaper {kgScope:$scope})-[r:SCOPED_HAS_OPENALEX_TOPIC]->(t:ScopedOpenAlexTopic {kgScope:$scope})
RETURN t.name AS topic,count(*) AS papers ORDER BY papers DESC LIMIT 20;
