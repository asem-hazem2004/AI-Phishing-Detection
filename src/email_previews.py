"""Create display-only, redacted email previews from verified evaluation text."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.config import DATASET_PATH, LEGITIMATE
from src.prepare_dataset import SOURCE_SHA256
from src.text import normalize_text

SPANISH_SUBJECTS = DATASET_PATH.with_name("spaphish_v5_redacted_subjects.json")

# Use a deliberately limited vocabulary for quotations from the anonymized data.
# The first vocabulary also preserves the explorer's existing seed and ordering.
_CORE_WORDS = {
    "en": frozenset("""
        academic access account activity address administrator agenda annual application
        archive attendance audit availability balance budget calendar campus card catalogue
        certificate changes charges class client club communication company conference
        confirmation contact course credit customer deadline delivery department
        details discussion document documentation draft education email event expenses
        family feedback file finance folder form forum group guide history holiday
        information invoice item language learning letter library location maintenance
        manager materials meeting member membership message minutes monthly news
        newsletter notes notification office order organization package parcel
        participants payment payroll plan policy privacy process profile
        program project proposal publication receipt reference refund release report
        request research reservation response results review schedule school
        security service session shipment shipping statement status student subject
        subscription summary support survey system team template term terms ticket time
        training travel update verification version week workshop year
    """.split()),
    "es": frozenset("""
        acceso actividad acta actualización administración agenda anual archivo área
        asignatura asistencia atención auditoría aviso balance beca biblioteca boletín
        calendario cambio cambios campaña carpeta catálogo certificado cita clase cliente
        club comercial comunicación comunidad conferencia confirmación consulta contacto
        contrato control correo curso datos departamento depósito descripción detalle
        detalles dirección discusión documento documentación edición educación equipo
        entrega envío escuela estado estudio evento factura fecha fondo formación
        formulario foro gastos gestión grupo guía horario información informe inscripción
        institución inventario investigación jornada lectura lista mantenimiento marca
        materiales mensaje mes mensual modificación motivo noticias nota notas
        notificación oficina operación orden organización pago paquete pedido plazo plan
        plantilla política presentación presupuesto privacidad proceso programa propuesta
        proyecto publicación recibo registro reglamento reporte reserva respuesta
        resultados resumen revisión reunión saldo sección seguridad semana semestre
        seminario servicio sesión sistema solicitud soporte suscripción taller tarjeta
        tarea tema términos trámite transferencia transporte universidad
        verificación versión viaje
    """.split()),
}
_QUOTABLE_WORDS = {
    "en": _CORE_WORDS["en"] | frozenset("""
        a about after again all also am an and any are as at available be been before being
        below both but by can cancelled closed completed confirm confirmed continued
        could current currently delivered due during each earlier ended every expected
        final finished following for from further had has have help here how i if in
        included including initial internal into is it its just keep latest later
        listed made might more most moved moving new next no now of official on once
        only open opened or other our out over pending planned please previous
        processed published received recent recently registered regular remaining
        reminded reminder removed requested required resolved revised same scheduled
        see send sent shared short should since some start started still submitted
        successful successfully such temporary than thank thanks that the their
        them then there these they this those through to today together tomorrow
        too upcoming updated useful valid various via was we welcome were what
        when where whether which while who why with within without would you your
        accepted acceptance accounts activities alerts applications arrangements
        automated award bookings boxes breaks building cancelled catalogs classrooms
        colleagues comments community conditions conferences courses customers
        days deliveries departments documents downloads exams facilities files
        forms graduation groups guests hours invoices invitations issued lectures
        lessons meetings members messages modules notifications opportunities
        orders packages pages payments periods policies presentations procedures
        programs projects publications purchase purchases questions records refunds
        reports reservations returns rooms sessions shipments statements students
        subscriptions tickets topics updates users weeks workshops
        acknowledgement action activated anniversary appreciates attached bank banking
        between book call charge chat complete compiled compile congratulations contribute
        contributed coordination cover deadline dietary download drive end evening
        everything flexible forward headquarters internal lately library live lunch
        need needed noon note onboarding perform preferences product recording renews
        resource resources sections sign specification story sync timeline together
        upcoming upload view watch welcome wiki work
    """.split()),
    "es": _CORE_WORDS["es"] | frozenset("""
        a abierta abierto actual actualizada actualizado además ahora al algo algún alguna
        algunas algunos ante antes aquí así algunas aquellas aquellos aun aunque bajo bien
        cada casi cerca como con conforme contra continúa cualquier cuando cuanto cuáles cómo
        da dado dar de deben deber después desde donde durante e el ella ellas ellos en
        entre era eran es esa esas ese esos esta está están estas este esto estos etc
        excepto fuera fueron gracias ha haber habido habíamos hablan hace hacia han
        hasta hay hoy incluir incluye incluidas incluido incluidos informa informamos
        informó junto la las le les lo los luego más mayor mediante mejor menos mi
        mientras misma mismo mucha muchas mucho muchos muy necesitar necesita ningún
        ninguna no nos nuestras nuestro nuestros nueva nuevas nuevo nuevos o otras
        otro otros para parte pasado pendiente pero poco podemos podrán podrá porque
        por posterior previa previo primera primero próxima próximas próximo próximos
        publicada publicado puede pueden pues queda quedan que qué realizada realizado
        recibir recibido recordamos recuerda reciba recientemente registrado regular se
        sean según seguirá ser será serán sería si sido siempre sin sobre son su sus
        también tan tanto te tenemos tendrá tendrán tiene tienen toda todas todo todos
        tras trata tu tus un una unas único uno unos usted ustedes va van varias varios
        vez vía vigente ya y
        acompañamiento actividades actualizaciones adicionales administrativos
        adjunta adjuntas adjunto adjuntos alumnos análisis anteriores anuncios
        aplicaciones aprobada aprobado artículos asuntos atención beneficios
        bienvenida billetes buenas buenos cancelación cancelada cancelado candidaturas
        capacitaciones catálogos celebrará centros certificados charlas citas
        ciudadanos clientes clases comenzar comenta comentarios compras comprobante
        comprobantes condiciones conferencias consultas convocatorias copias
        coordinación cursos cuentas debates decisiones descuentos días digital
        disponible disponibles distribución divisiones documental documentos
        domicilios educativo educativas educativos empleados entidades encuesta
        encargados enlaces entregas entradas envío enviada enviados equipos
        espacios estudiantes estudios evaluaciones experiencias fichas final
        finales fondos formatos formularios funcionará funcionarios general
        generales grabación horarios horas inicio instalaciones inscripciones
        interesados intercambio invitación invitaciones invitados jornadas
        laboratorios labores lanzamiento lecturas lecciones listado líneas local
        locales materiales matrículas mensualidad miembros módulos novedades nueva
        obligaciones oficinas opciones oficiales opiniones páginas pagos participantes
        participarán participación pases pedidos pendientes permisos personal
        plazas presentación presentaciones próximos publicada publicaciones
        puesto puestos preguntas prueba pruebas pruebas pública público
        recordatorio reducida reglamentos registros retraso reembolso reclamos
        reuniones revisión revisiones reglas responsables resultados reservas
        salud saludos servicios sesiones solicitado solicitar solicitudes soporte
        sugerencias tablas talleres tarjetas tareas temario tiempos títulos
        turno turnos usuarios ventas vigente voluntarios zonas
        acerca acuerdo anterior atentamente aún aviso bienvenido caso centro ciclo
        comienzan comienza comenzar confirmada confirmado consulta consultar contenido
        continúa continuar copiar copia cordial cordiales correo correos cuenta cuentas
        duda dudas electrónico electrónica electrónicos electrónicas enviado envió
        he hemos iniciar línea medio modificar momento notificaciones nuestra
        siguiente siguientes plataforma poder poderlo portal protección quedan
        reservado reservados relacionada revisar seguir solo tiempo través uso ver
        vista web derechos futuro tienes puedes estamos eres estás utilizar usar
    """.split()),
}
_GENERIC = frozenset("email emails information message messages text correo información mensaje mensajes texto".split())
_ARCHIVE_SECRET_WORDS = frozenset({
    "password", "passcode", "otp", "pin", "username", "contraseña", "clave", "usuario",
})
_PRIVATE_CONTEXT = _ARCHIVE_SECRET_WORDS | frozenset("""
    dear hi hello mr mrs ms dr prof recipient sender named surname name telephone phone
    hola estimado estimada estimados estimadas sr sra dra profesor profesora
    destinatario remitente nombre apellidos apellido teléfono telefono domicilio
""".split())


def _rules(*rows: tuple[str, str, str]) -> tuple[tuple[str, dict[str, re.Pattern[str]]], ...]:
    return tuple(
        (name, {lang: re.compile(r"\b(?:" + value + r")\b") for lang, value in (("en", en), ("es", es))})
        for name, en, es in rows
    )


_TOPICS = _rules(
    ("account access", r"account|log in|sign in|password|credentials|unusual activity",
     r"cuentas?|inici[oa]r? sesión|contraseña|credenciales|actividad inusual|acceso a (?:tu|su) perfil"),
    ("payments or billing", r"payments?|refunds?|invoice|billing|transactions?|bank|funds|balance",
     r"pagos?|reembolsos?|facturas?|facturación|transacci(?:ón|ones)|banco|saldo|depósito"),
    ("delivery or orders", r"deliver(?:y|ed)|packages?|parcels?|shipments?|orders?",
     r"entregas?|paquetes?|envío|pedidos?|mensajería"),
    ("meetings or events", r"meetings?|conferences?|calendar|workshops?|events?|reservations?",
     r"reuni(?:ón|ones)|conferencias?|calendario|taller(?:es)?|eventos?|reservas?"),
    ("documents or records", r"documents?|files?|records?|report|forms?|application",
     r"documentos?|archivos?|registros?|reportes?|informes?|formularios?"),
    ("education or training", r"courses?|classes|training|university|students?|school|campus",
     r"cursos?|clases?|formación|universidad|estudiantes?|escuela|seminarios?"),
    ("prizes or offers", r"prizes?|rewards?|gift cards?|giveaway|discounts?|promotions?",
     r"premios?|recompensas?|tarjetas? de regalo|sorteos?|descuentos?|ofertas?|promociones?"),
    ("subscriptions or service", r"subscriptions?|memberships?|services?|customer support|newsletter",
     r"suscripci(?:ón|ones)|membresía|servicios?|atención al cliente|boletín"),
    ("information or announcements", r"announcements?|updates?|notifications?|communications?|press release",
     r"anuncios?|actualizaci(?:ón|ones)|notificaci(?:ón|ones)|comunicados?|novedades|informaci(?:ón|ones)"),
    ("employment or staffing", r"payroll|job offer|employment|recruitment|interview",
     r"nómina|oferta de empleo|reclutamiento|entrevista|contratación"),
    ("health or appointments", r"appointments?|health|clinic|medical",
     r"citas?|salud|clínic[ao]|médic[ao]"),
)

_INDICATORS = _rules(
    ("The wording applies time pressure.",
     r"urgent|immediately|final notice|act now|limited time|as soon as possible|within (?:the next )?(?:few )?(?:hours|minutes)|action required",
     r"urgente|inmediatamente|de inmediato|últim[oa] aviso|tiempo limitado|lo antes posible|en las próximas horas"),
    ("The message warns of restricted access or suspension.",
     r"account (?:\w+ ){0,4}(?:suspend\w*|lock\w*|clos\w*|disable\w*)|lose access|prevent suspension",
     r"cuenta (?:\w+ ){0,5}(?:suspend\w*|bloque\w*|cerrad[ao]|desactiv\w*)|perder (?:el )?acceso|evitar (?:la )?suspensión"),
    ("The wording asks for identity, sign-in, or sensitive information.",
     r"(?:verify|confirm|update|provide|enter|send|share|submit) (?:\w+ ){0,3}"
     r"(?:identity|password|credentials|security code|verification code|personal information|login details)"
     r"|sign in to (?:verify|confirm)",
     r"(?:verifi(?:car|ca|que)|confirm(?:ar|a|e)|actuali(?:zar|za|ce)|introdu(?:cir|ce|zca)|proporcio(?:nar|na|ne)) "
     r"(?:\w+ ){0,4}(?:identidad|contraseña|credenciales|código|datos personales|datos bancarios)"),
    ("The wording asks the reader to follow a link or take a step outside the message.",
     r"click (?:\w+ ){0,3}(?:here|link|button|below)|(?:follow|visit|open|use) (?:\w+ ){0,3}(?:link|website|portal)"
     r"|reply (?:now|with|to this)|call (?:us|the number)|(?:download|open) (?:the )?(?:attachment|attached file)",
     r"(?:haz|haga|hacer) clic|pulsa (?:\w+ ){0,3}(?:enlace|botón|aquí)|(?:sigue|siga|abre|abra|visita|visite) "
     r"(?:\w+ ){0,3}(?:enlace|vínculo|portal)|responda (?:con|a este)|llame (?:al|ahora)|(?:abra|descargue) (?:el )?(?:archivo|adjunto)"),
    ("The message states there is an unexpected account or billing issue.",
     r"unusual activity|unrecognized (?:payment|charge)|failed payment|payment failed|billing issue|"
     r"(?:suspicious|unauthori[sz]ed) (?:activity|login|charge|transaction)",
     r"actividad (?:inusual|sospechosa)|pago (?:rechazado|fallido)|problema de facturación|"
     r"(?:cargo|acceso|transacción) no autorizad[ao]"),
    ("The wording requests money or payment details.",
     r"(?:pay|send|transfer|provide|confirm) (?:\w+ ){0,4}"
     r"(?:fee|payment|funds|money|card details|bank details|billing details)",
     r"(?:pagar|pague|realizar|realice|env[ií]e|enviar|transfiere|transferir) (?:\w+ ){0,4}"
     r"(?:pago|tasa|cuota|comisión|dinero|fondos|transferencia)"),
    ("The wording offers a reward or incentive.",
     r"(?:won|claim|redeem) (?:\w+ ){0,4}(?:prize|reward|gift|bonus|voucher)|selected as a winner",
     r"(?:ganaste|ganado|reclama|reclame|canjea|canjee) (?:\w+ ){0,4}(?:premio|regalo|recompensa|bono)"),
)


@dataclass(frozen=True)
class TextStatistics:
    words: int
    characters: int
    unique_words: int

    @property
    def average_word_length(self) -> float:
        return (self.characters - self.words + 1) / self.words if self.words else 0.0


@dataclass(frozen=True)
class EmailPreview:
    subject: str | None
    excerpt: str | None
    summary: str | None
    statistics: TextStatistics
    topics: tuple[str, ...]
    indicators: tuple[str, ...]
    had_neutral_preview: bool


def _quotation(
    tokens: list[str], language: str, *, limit: int, minimum: int, vocabulary: frozenset[str],
) -> str | None:
    """Select one readable passage, with at most two short omissions inside it."""
    allowed = []
    skip = 0
    for word in tokens:
        if word in _PRIVATE_CONTEXT:
            skip = 3
            allowed.append(False)
        else:
            allowed.append(skip == 0 and word in vocabulary)
            skip = max(0, skip - 1)

    # Form contiguous spans without crossing any token excluded from quotation.
    runs = []
    for index, visible in enumerate(allowed):
        if visible and (index == 0 or not allowed[index - 1]):
            runs.append([index, index + 1])
        elif visible:
            runs[-1][1] = index + 1

    core = _CORE_WORDS[language] - _GENERIC
    best_rank = (-1, -1)
    best = None
    for index, (start, _) in enumerate(runs):
        for end_index, (next_start, end) in enumerate(runs[index : index + 3], start=index):
            if end_index > index and next_start - runs[end_index - 1][1] > 2:
                break
            stop = min(end, start + limit)
            if next_start >= stop:
                break
            window = [
                tokens[position] for position in range(start, stop) if allowed[position]
            ]
            longest = max(min(right, stop) - left for left, right in runs[index : end_index + 1])
            if len(window) < minimum or longest < min(minimum, 5):
                continue
            context = sum(word in core for word in window)
            if not context and (minimum == 1 or longest < 8):
                continue
            redactions = end_index - index
            rank = (len(window) + 2 * context - 5 * redactions, -start)
            if rank > best_rank:
                best_rank, best = rank, (start, stop)

    if best is None:
        return None
    start, stop = best
    excerpt = ["…"] if start else []
    for index in range(start, stop):
        if allowed[index]:
            excerpt.append(tokens[index])
        elif not excerpt or excerpt[-1] != "…":
            excerpt.append("…")
    if stop < len(tokens):
        excerpt.append("…")
    return " ".join(excerpt)


def redacted_subject(text: str, language: str, actual: int) -> str | None:
    """Keep original subject words that can be safely displayed."""
    vocabulary = _QUOTABLE_WORDS[language] if actual == LEGITIMATE else _CORE_WORDS[language]
    return _quotation(normalize_text(text).split(), language, limit=15, minimum=1, vocabulary=vocabulary)


def read_spanish_subjects(dataset_digest: str, path: Path = SPANISH_SUBJECTS) -> dict[int, str]:
    """Load the optional display-only sidecar for the exact dataset version."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["dataset_sha256"] != dataset_digest or payload["source_sha256"] != SOURCE_SHA256:
            return {}
        words = _QUOTABLE_WORDS["es"] | {"…"}
        return {
            int(key): subject for key, subject in payload["subjects"].items()
            if key.isdecimal() and isinstance(subject, str) and all(word in words for word in subject.split())
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _matched_rules(text: str, language: str, rules: tuple[tuple[str, dict[str, re.Pattern[str]]], ...]) -> tuple[str, ...]:
    return tuple(label for label, patterns in rules if patterns[language].search(text))


def _had_neutral_preview(tokens: list[str], language: str) -> bool:
    """Keep record sampling stable with the previous neutral-preview preference."""
    skip = 0
    for word in tokens:
        if word in _ARCHIVE_SECRET_WORDS:
            skip = 3
        elif skip:
            skip -= 1
        elif word in _CORE_WORDS[language]:
            return True
    return False


def describe_email(text: str, language: str, actual: int, subject: str | None = None) -> EmailPreview:
    """Describe verified normalized text without changing its evaluation features."""
    tokens = text.split()
    topics = _matched_rules(text, language, _TOPICS)
    indicators = _matched_rules(text, language, _INDICATORS)
    excerpt = summary = None
    if actual == LEGITIMATE:
        excerpt = _quotation(
            tokens, language, limit=44, minimum=min(6, max(3, len(tokens))),
            vocabulary=_QUOTABLE_WORDS[language],
        )
    else:
        if not topics and not indicators:
            other_language = "en" if language == "es" else "es"
            topics = _matched_rules(text, other_language, _TOPICS)
            indicators = _matched_rules(text, other_language, _INDICATORS)
        sentences = [f"The message discusses {' and '.join(topics[:2])}."] if topics else []
        sentences.extend(indicators[:2])
        summary = " ".join(sentences) or "The summary rules could not identify a specific topic or request in the archived text."
    return EmailPreview(
        subject, excerpt, summary,
        TextStatistics(len(tokens), len(text), len(set(tokens))),
        topics, indicators, _had_neutral_preview(tokens, language),
    )
