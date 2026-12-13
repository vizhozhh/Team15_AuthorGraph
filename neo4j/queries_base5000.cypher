// Neo4j Browser: chọn scope mới đã published.
:param scope => 'btl-v2-base5000-fc7d8c5f8b11';
MATCH (s:ResearchGraphSnapshot {kgScope:$scope,status:'published'}) RETURN s;

// Bài chính theo trạng thái chủ đề; không đếm reference stub.
MATCH (p:ScopedPaper {kgScope:$scope})
WHERE p.scope_role IN ['legacy_base','new_extension']
RETURN p.scope_role,p.topic_status,count(*) ORDER BY p.scope_role,p.topic_status;

// 18 loại quan hệ và mức kiểm chứng.
MATCH (:ScopedResearchEntity {kgScope:$scope})-[r]->()
WHERE r.kgScope=$scope
RETURN type(r),r.validation_status,count(*) ORDER BY type(r),r.validation_status;

// Mạng đồng tác giả core có bằng chứng, không trộn context/citation.
MATCH (a:ScopedAuthor {kgScope:$scope})-[r:SCOPED_COAUTHOR_WITH]-(b:ScopedAuthor {kgScope:$scope})
WHERE r.analysis_eligible=true AND r.core_support_count>0 AND a.kgId<b.kgId
RETURN a.name,b.name,r.verified_weight,r.paper_ids LIMIT 100;

// Tác giả, bài, cơ quan và topic có bằng chứng theo từng bài.
MATCH (a:ScopedAuthor {kgScope:$scope})-[:SCOPED_AUTHORED]->(p:ScopedPaper {kgScope:$scope})-[:SCOPED_HAS_TOPIC]->(t:ScopedTopic {kgScope:$scope})
WHERE p.topic_status='core'
OPTIONAL MATCH (p)-[f:SCOPED_HAS_AFFILIATION {kgScope:$scope}]->(o:ScopedOrganization {kgScope:$scope})
WHERE a.kgId IN f.author_ids
RETURN a.name,p.title,p.year,o.name,t.name,f.evidence_id LIMIT 100;

// Trích dẫn đã phân giải; chiều từ bài trích đến bài được trích.
MATCH (p:ScopedPaper {kgScope:$scope})-[r:SCOPED_CITES_PAPER]->(q:ScopedPaper {kgScope:$scope})
WHERE r.target_resolved=true
RETURN p.title,q.title,r.evidence_id LIMIT 100;

// Cạnh cũ còn cần phục hồi/xác minh.
MATCH (:ScopedResearchEntity {kgScope:$scope})-[r]->()
WHERE r.kgScope=$scope AND r.validation_status='legacy_only'
RETURN type(r),r.legacy_file,r.legacy_row_index,r.legacy_weight LIMIT 100;
