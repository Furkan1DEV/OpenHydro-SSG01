"""Narrow STEP Part-21 entity graph inspection, not a general STEP validator.

Preserves quoted strings/doubled apostrophes; comments cannot inject entities.
Only explicit numeric plane/axis/vertex definitions are interpreted. No healing,
tolerance acceptance, unit conversion inference, or geometry promotion.
"""
import math
import re

REF = re.compile(r'#(\d+)')
REAL = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?'


def parse_entities(text):
    # Mask strings and comments for delimiting statements; preserve actual
    # string bytes in stored entity definitions. STEP uses ; outside strings.
    masked = list(text)
    for match in re.finditer(r"/\*.*?\*/|'(?:''|[^'])*'", text, re.S):
        masked[match.start():match.end()] = ' '*(match.end()-match.start())
    flat=''.join(masked)
    result={}
    for match in re.finditer(r'#(\d+)\s*=([^;]*);',flat,re.S):
        identity=int(match[1])
        if identity in result:raise ValueError('Duplicate STEP entity')
        start=flat.index('=',match.start(),match.end())+1
        body=text[start:match.end()-1].strip()
        # Comments inside entity definitions do not contribute references.
        result[identity]=re.sub(r"'(?:''|[^'])*'|/\*.*?\*/",
            lambda m: ' ' if m[0].startswith('/*') else m[0],body,flags=re.S).strip()
    if not result:raise ValueError('No STEP entities')
    return result


def references(body):
    unquoted=re.sub(r"'(?:''|[^'])*'",'',body)
    return [int(x) for x in REF.findall(unquoted)]


def kind(body):
    match=re.match(r'([A-Z][A-Z0-9_]*)\s*\(',body)
    if not match:raise ValueError('Simple STEP entity required')
    return match[1]


def descendants(entities, start):
    pending=[start];seen=set()
    while pending:
        current=pending.pop()
        if current in seen:continue
        if current not in entities:raise ValueError('Dangling STEP reference')
        seen.add(current);pending.extend(references(entities[current]))
    return seen


def triple(body, expected):
    if kind(body)!=expected:raise ValueError('Unexpected coordinate entity')
    match=re.search(r'\(\s*('+REAL+r')\s*,\s*('+REAL+r')\s*,\s*('+REAL+r')\s*\)\s*\)\s*$',body)
    if not match:raise ValueError('Explicit three coordinates required')
    values=[float(match[i]) for i in (1,2,3)]
    if not all(math.isfinite(x) for x in values):raise ValueError('Nonfinite coordinate')
    return values


def planar_vertex_offsets(entities, face_id):
    face=entities[face_id]
    if kind(face)!='ADVANCED_FACE':raise ValueError('ADVANCED_FACE required')
    ids=references(face)
    planes=[i for i in ids if kind(entities[i])=='PLANE']
    if len(planes)!=1:raise ValueError('Exactly one explicit plane required')
    plane_id=planes[0]
    placement=references(entities[plane_id])
    if len(placement)!=1 or kind(entities[placement[0]])!='AXIS2_PLACEMENT_3D':
        raise ValueError('Explicit plane placement required')
    placement_ids=references(entities[placement[0]])
    if len(placement_ids)!=3:raise ValueError('Explicit origin/axis/reference required')
    origin=triple(entities[placement_ids[0]],'CARTESIAN_POINT')
    axis=triple(entities[placement_ids[1]],'DIRECTION')
    length=math.sqrt(sum(x*x for x in axis))
    if length==0 or not math.isfinite(length):raise ValueError('Nonzero finite axis required')
    normal=[x/length for x in axis]
    vertices=[]
    for identity in sorted(descendants(entities,face_id)):
        if kind(entities[identity])!='VERTEX_POINT':continue
        refs=references(entities[identity])
        if len(refs)!=1:raise ValueError('Explicit vertex point required')
        point=triple(entities[refs[0]],'CARTESIAN_POINT')
        distance=sum((x-o)*n for x,o,n in zip(point,origin,normal))
        vertices.append(dict(vertex_entity=identity,point_entity=refs[0],
                             point_coordinates=point,signed_plane_distance=distance))
    if not vertices:raise ValueError('No explicit boundary vertices')
    return dict(face_entity=face_id,plane_entity=plane_id,origin=origin,unit_normal=normal,
        vertex_count=len(vertices),vertices=vertices,
        max_absolute_vertex_plane_distance=max(abs(v['signed_plane_distance']) for v in vertices),
        scope='Only explicit boundary vertices against untrimmed plane; not whole-curve/surface validation')
